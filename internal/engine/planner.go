package engine

import (
	"bufio"
	"context"
	"encoding/binary"
	"errors"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"time"
)

const (
	ggufMagic   = "GGUF"
	ggufTypeU8  = 0
	ggufTypeI8  = 1
	ggufTypeU16 = 2
	ggufTypeI16 = 3
	ggufTypeU32 = 4
	ggufTypeI32 = 5
	ggufTypeF32 = 6
	ggufTypeBol = 7
	ggufTypeStr = 8
	ggufTypeArr = 9
	ggufTypeU64 = 10
	ggufTypeI64 = 11
	ggufTypeF64 = 12

	autoTargetCtx     = 131072
	fitMinCtx         = 8192
	fallbackCtx       = 4096
	defaultUBatch     = 512
	vramFitFraction   = 0.97
	vramReserveFloor  = 512.0  // MiB
	pipelineOverhead  = 1024.0 // MiB per GPU (compute buffers + CUDA/driver overhead)
	defaultCheckpts   = 8
	maxGGUFStringLen  = 4 * 1024 * 1024
	maxGGUFArrayItems = 2 * 1024 * 1024
)

type gpuInfo struct {
	Available bool
	Name      string
	TotalMiB  int
	FreeMiB   int
}

type ggufMeta struct {
	Architecture          string
	Name                  string
	BaseName              string
	BaseModelName         string
	ContextLength         int
	BlockCount            int
	EmbeddingLength       int
	HeadCount             int
	HeadCountKV           int
	HeadCountKVByLayer    []int
	KeyLength             int
	ValueLength           int
	KeyLengthSWA          int
	ValueLengthSWA        int
	KeyLengthMLA          int
	KVLoraRank            int
	SlidingWindow         int
	SlidingWindowPattern  []bool
	SharedKVLayers        int
	SSMInnerSize          int
	SSMStateSize          int
	SSMGroupCount         int
	SSMConvKernel         int
	FullAttentionInterval int
	DFlashBlockSize       int
	DFlashSelectorRank    int
	DFlashSelectorTopK    int
	HasChatTemplate       bool
	SupportsReasoning     bool
}

type matchedDraft struct {
	Path      string
	Size      int64
	SpecType  string
	DraftNMax int
}

var deviceLineRe = regexp.MustCompile(`(?i)^\s*(CUDA|ROCm|HIP|Vulkan|Metal|SYCL|OpenCL)\d*\s*:\s*(.+?)\s*\((\d+)\s*MiB,\s*(\d+)\s*MiB\s+free\)`)

func probeGPU(executable string) gpuInfo {
	if executable == "" {
		return gpuInfo{}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, executable, "--list-devices")
	cmd.Dir = filepath.Dir(executable)
	configureProcess(cmd)
	out, err := cmd.CombinedOutput()
	if err != nil && len(out) == 0 {
		return gpuInfo{}
	}
	return parseDeviceList(string(out))
}

func parseDeviceList(output string) gpuInfo {
	var best gpuInfo
	for _, line := range strings.Split(output, "\n") {
		m := deviceLineRe.FindStringSubmatch(line)
		if len(m) != 5 {
			continue
		}
		total, err1 := strconv.Atoi(m[3])
		free, err2 := strconv.Atoi(m[4])
		if err1 != nil || err2 != nil || free <= 0 {
			continue
		}
		if !best.Available || free > best.FreeMiB {
			best = gpuInfo{
				Available: true,
				Name:      strings.TrimSpace(m[2]),
				TotalMiB:  total,
				FreeMiB:   free,
			}
		}
	}
	return best
}

func readGGUFMeta(path string) (ggufMeta, error) {
	f, err := os.Open(path)
	if err != nil {
		return ggufMeta{}, err
	}
	defer f.Close()

	r := bufio.NewReaderSize(f, 64*1024)
	var magic [4]byte
	if _, err := io.ReadFull(r, magic[:]); err != nil {
		return ggufMeta{}, err
	}
	if string(magic[:]) != ggufMagic {
		return ggufMeta{}, errors.New("not a GGUF file")
	}
	var version uint32
	if err := binary.Read(r, binary.LittleEndian, &version); err != nil {
		return ggufMeta{}, err
	}
	if version < 2 || version > 3 {
		return ggufMeta{}, errors.New("unsupported GGUF version")
	}
	var tensorCount, kvCount uint64
	if err := binary.Read(r, binary.LittleEndian, &tensorCount); err != nil {
		return ggufMeta{}, err
	}
	if err := binary.Read(r, binary.LittleEndian, &kvCount); err != nil {
		return ggufMeta{}, err
	}
	if kvCount > 65536 {
		return ggufMeta{}, errors.New("invalid GGUF kv count")
	}

	var meta ggufMeta
	rawInts := map[string]int{}
	rawIntArrays := map[string][]int{}
	rawBoolArrays := map[string][]bool{}

	for i := uint64(0); i < kvCount; i++ {
		key, err := readGGUFString(r)
		if err != nil {
			return meta, err
		}
		var vtype uint32
		if err := binary.Read(r, binary.LittleEndian, &vtype); err != nil {
			return meta, err
		}
		if err := readOrSkipGGUFValue(r, key, vtype, &meta, rawInts, rawIntArrays, rawBoolArrays); err != nil {
			return meta, err
		}
	}

	arch := meta.Architecture
	if arch != "" {
		p := arch + "."
		meta.ContextLength = rawInts[p+"context_length"]
		meta.BlockCount = rawInts[p+"block_count"]
		meta.EmbeddingLength = rawInts[p+"embedding_length"]
		meta.HeadCount = rawInts[p+"attention.head_count"]
		meta.HeadCountKV = rawInts[p+"attention.head_count_kv"]
		meta.HeadCountKVByLayer = rawIntArrays[p+"attention.head_count_kv"]
		meta.KeyLength = rawInts[p+"attention.key_length"]
		meta.ValueLength = rawInts[p+"attention.value_length"]
		meta.KeyLengthSWA = rawInts[p+"attention.key_length_swa"]
		meta.ValueLengthSWA = rawInts[p+"attention.value_length_swa"]
		meta.KeyLengthMLA = rawInts[p+"attention.key_length_mla"]
		meta.KVLoraRank = rawInts[p+"attention.kv_lora_rank"]
		meta.SlidingWindow = rawInts[p+"attention.sliding_window"]
		meta.SlidingWindowPattern = rawBoolArrays[p+"attention.sliding_window_pattern"]
		meta.SharedKVLayers = rawInts[p+"attention.shared_kv_layers"]
		meta.SSMInnerSize = rawInts[p+"ssm.inner_size"]
		meta.SSMStateSize = rawInts[p+"ssm.state_size"]
		meta.SSMGroupCount = rawInts[p+"ssm.group_count"]
		meta.SSMConvKernel = rawInts[p+"ssm.conv_kernel"]
		meta.FullAttentionInterval = rawInts[p+"full_attention_interval"]
		meta.DFlashBlockSize = rawInts[p+"block_size"]
		meta.DFlashSelectorRank = rawInts[p+"selector_rank"]
		meta.DFlashSelectorTopK = rawInts[p+"selector_top_k"]
	}
	return meta, nil
}

func wantGGUFKey(key string) bool {
	switch key {
	case "general.architecture", "general.name", "general.basename", "general.base_model.0.name", "tokenizer.chat_template":
		return true
	}
	for _, suffix := range []string{
		".context_length",
		".block_count",
		".embedding_length",
		".attention.head_count",
		".attention.head_count_kv",
		".attention.key_length",
		".attention.value_length",
		".attention.key_length_swa",
		".attention.value_length_swa",
		".attention.key_length_mla",
		".attention.kv_lora_rank",
		".attention.sliding_window",
		".attention.sliding_window_pattern",
		".attention.shared_kv_layers",
		".ssm.inner_size",
		".ssm.state_size",
		".ssm.group_count",
		".ssm.conv_kernel",
		".full_attention_interval",
		".block_size",
		".selector_rank",
		".selector_top_k",
	} {
		if strings.HasSuffix(key, suffix) {
			return true
		}
	}
	return false
}

func readOrSkipGGUFValue(
	r *bufio.Reader,
	key string,
	vtype uint32,
	meta *ggufMeta,
	rawInts map[string]int,
	rawIntArrays map[string][]int,
	rawBoolArrays map[string][]bool,
) error {
	keep := wantGGUFKey(key)
	switch vtype {
	case ggufTypeU8:
		var v uint8
		if err := binary.Read(r, binary.LittleEndian, &v); err != nil {
			return err
		}
		if keep {
			rawInts[key] = int(v)
		}
	case ggufTypeI8:
		var v int8
		if err := binary.Read(r, binary.LittleEndian, &v); err != nil {
			return err
		}
		if keep {
			rawInts[key] = int(v)
		}
	case ggufTypeU16:
		var v uint16
		if err := binary.Read(r, binary.LittleEndian, &v); err != nil {
			return err
		}
		if keep {
			rawInts[key] = int(v)
		}
	case ggufTypeI16:
		var v int16
		if err := binary.Read(r, binary.LittleEndian, &v); err != nil {
			return err
		}
		if keep {
			rawInts[key] = int(v)
		}
	case ggufTypeU32:
		var v uint32
		if err := binary.Read(r, binary.LittleEndian, &v); err != nil {
			return err
		}
		if keep {
			rawInts[key] = int(v)
		}
	case ggufTypeI32:
		var v int32
		if err := binary.Read(r, binary.LittleEndian, &v); err != nil {
			return err
		}
		if keep {
			rawInts[key] = int(v)
		}
	case ggufTypeU64:
		var v uint64
		if err := binary.Read(r, binary.LittleEndian, &v); err != nil {
			return err
		}
		if keep && v <= math.MaxInt {
			rawInts[key] = int(v)
		}
	case ggufTypeI64:
		var v int64
		if err := binary.Read(r, binary.LittleEndian, &v); err != nil {
			return err
		}
		if keep {
			rawInts[key] = int(v)
		}
	case ggufTypeF32:
		return skipBytes(r, 4)
	case ggufTypeF64:
		return skipBytes(r, 8)
	case ggufTypeBol:
		return skipBytes(r, 1)
	case ggufTypeStr:
		if !keep {
			return skipGGUFString(r)
		}
		s, err := readGGUFString(r)
		if err != nil {
			return err
		}
		switch key {
		case "general.architecture":
			meta.Architecture = strings.TrimSpace(s)
		case "general.name":
			meta.Name = strings.TrimSpace(s)
		case "general.basename":
			meta.BaseName = strings.TrimSpace(s)
		case "general.base_model.0.name":
			meta.BaseModelName = strings.TrimSpace(s)
		case "tokenizer.chat_template":
			meta.HasChatTemplate = strings.TrimSpace(s) != ""
			low := strings.ToLower(s)
			if strings.Contains(low, "enable_thinking") || strings.Contains(low, "<think>") || strings.Contains(low, "reasoning_content") {
				meta.SupportsReasoning = true
			}
		}
	case ggufTypeArr:
		var elemType uint32
		var count uint64
		if err := binary.Read(r, binary.LittleEndian, &elemType); err != nil {
			return err
		}
		if err := binary.Read(r, binary.LittleEndian, &count); err != nil {
			return err
		}
		if count > maxGGUFArrayItems {
			return errors.New("GGUF array too large")
		}
		if keep && elemType == ggufTypeBol && count <= 4096 {
			arr := make([]bool, count)
			for j := uint64(0); j < count; j++ {
				b, err := r.ReadByte()
				if err != nil {
					return err
				}
				arr[j] = b != 0
			}
			rawBoolArrays[key] = arr
			return nil
		}
		if keep && (elemType == ggufTypeU32 || elemType == ggufTypeI32) && count <= 4096 {
			arr := make([]int, count)
			for j := uint64(0); j < count; j++ {
				var v uint32
				if err := binary.Read(r, binary.LittleEndian, &v); err != nil {
					return err
				}
				arr[j] = int(v)
			}
			rawIntArrays[key] = arr
			return nil
		}
		return skipGGUFArray(r, elemType, count)
	default:
		return errors.New("unknown GGUF value type")
	}
	return nil
}

func readGGUFString(r *bufio.Reader) (string, error) {
	var n uint64
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
		return "", err
	}
	if n > maxGGUFStringLen {
		return "", errors.New("GGUF string too large")
	}
	buf := make([]byte, n)
	if _, err := io.ReadFull(r, buf); err != nil {
		return "", err
	}
	return string(buf), nil
}

func skipGGUFString(r *bufio.Reader) error {
	var n uint64
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
		return err
	}
	if n > maxGGUFStringLen {
		return errors.New("GGUF string too large")
	}
	return skipBytes(r, int64(n))
}

func skipGGUFArray(r *bufio.Reader, elemType uint32, count uint64) error {
	if elemSize := ggufFixedSize(elemType); elemSize > 0 {
		return skipBytes(r, int64(count)*int64(elemSize))
	}
	if elemType == ggufTypeStr {
		for i := uint64(0); i < count; i++ {
			if err := skipGGUFString(r); err != nil {
				return err
			}
		}
		return nil
	}
	if elemType == ggufTypeArr {
		for i := uint64(0); i < count; i++ {
			var subType uint32
			var subCount uint64
			if err := binary.Read(r, binary.LittleEndian, &subType); err != nil {
				return err
			}
			if err := binary.Read(r, binary.LittleEndian, &subCount); err != nil {
				return err
			}
			if err := skipGGUFArray(r, subType, subCount); err != nil {
				return err
			}
		}
		return nil
	}
	return errors.New("unknown GGUF array element type")
}

func ggufFixedSize(t uint32) int {
	switch t {
	case ggufTypeU8, ggufTypeI8, ggufTypeBol:
		return 1
	case ggufTypeU16, ggufTypeI16:
		return 2
	case ggufTypeU32, ggufTypeI32, ggufTypeF32:
		return 4
	case ggufTypeU64, ggufTypeI64, ggufTypeF64:
		return 8
	default:
		return 0
	}
}

func skipBytes(r *bufio.Reader, n int64) error {
	if n <= 0 {
		return nil
	}
	_, err := io.CopyN(io.Discard, r, n)
	return err
}

func kvBytesPerElem(cacheType string) float64 {
	switch strings.ToLower(strings.TrimSpace(cacheType)) {
	case "f32":
		return 4.0
	case "f16", "bf16", "", "auto":
		return 2.0
	case "q8_0":
		return 34.0 / 32.0
	case "q5_1":
		return 0.75
	case "q5_0":
		return 0.6875
	case "q4_1":
		return 0.625
	case "q4_0", "iq4_nl":
		return 0.5625
	default:
		return 2.0
	}
}

func padKVCells(n int) int {
	if n <= 0 {
		return 0
	}
	return ((n + 255) / 256) * 256
}

func kvCellLayout(nCtx, nParallel int, kvUnified bool) (slots, streams, cellsPerStream int) {
	slots = max(1, nParallel)
	padded := padKVCells(nCtx)
	if kvUnified {
		streams = 1
		cellsPerStream = padded
	} else {
		streams = slots
		cellsPerStream = padKVCells(padded / slots)
	}
	return slots, streams, cellsPerStream
}

func (m ggufMeta) canEstimateKV() bool {
	return m.BlockCount > 0 && (m.HeadCount > 0 || m.HeadCountKV > 0 || len(m.HeadCountKVByLayer) > 0 || m.KVLoraRank > 0)
}

func (m ggufMeta) kvHeadsForLayer(idx, fallback int) int {
	if idx < len(m.HeadCountKVByLayer) {
		return m.HeadCountKVByLayer[idx]
	}
	return fallback
}

func (m ggufMeta) legacyHeadDim() int {
	if m.EmbeddingLength > 0 && m.HeadCount > 0 {
		return m.EmbeddingLength / m.HeadCount
	}
	return 128
}

func (m ggufMeta) mambaRecurrentBytes(nParallel int) int64 {
	if m.SSMInnerSize <= 0 || m.SSMStateSize <= 0 {
		return 0
	}
	nLayers := m.BlockCount
	nSSM := nLayers
	if m.FullAttentionInterval > 0 {
		nAttn := (nLayers + m.FullAttentionInterval - 1) / m.FullAttentionInterval
		nSSM = max(0, nLayers-nAttn)
	}
	slots := max(1, nParallel)
	convK := max(1, m.SSMConvKernel)
	perLayer := int64(m.SSMInnerSize*m.SSMStateSize*4 + m.SSMInnerSize*convK*4)
	return int64(nSSM) * int64(slots) * perLayer
}

// estimateKVCacheBytes mirrors Unsloth's 5-path architecture-aware KV cache VRAM estimator.
func estimateKVCacheBytes(m ggufMeta, nCtx int, cacheType string, nParallel int, kvUnified, flashAttn bool) int64 {
	if !m.canEstimateKV() || nCtx <= 0 {
		return 0
	}
	nLayersKV := max(1, m.BlockCount-m.SharedKVLayers)
	nKV := m.HeadCountKV
	if nKV <= 0 {
		nKV = max(1, m.HeadCount)
	}
	bpeK := kvBytesPerElem(cacheType)
	bpeV := bpeK
	if !flashAttn && bpeV < 2.0 {
		bpeV = 2.0
	}

	slots, streams, cellsPerStream := kvCellLayout(nCtx, nParallel, kvUnified)
	totalCells := float64(cellsPerStream * streams)

	// Path 1: MLA (compressed KV latent + RoPE, K-only)
	if m.KVLoraRank > 0 {
		nKVMLA := m.HeadCountKV
		if nKVMLA <= 0 {
			nKVMLA = 1
		}
		ropeDim := m.KeyLengthMLA
		if ropeDim <= 0 {
			ropeDim = 64
		}
		keyLen := m.KeyLength
		if keyLen <= 0 {
			keyLen = m.KVLoraRank + ropeDim
		}
		nMLALayers := nLayersKV
		if len(m.HeadCountKVByLayer) > 0 {
			attn := 0
			for i := 0; i < nLayersKV; i++ {
				if m.kvHeadsForLayer(i, nKVMLA) > 0 {
					attn++
				}
			}
			nMLALayers = max(1, attn)
		}
		return int64(float64(nMLALayers)*totalCells*float64(nKVMLA*keyLen)*bpeK) + m.mambaRecurrentBytes(nParallel)
	}

	keyLen, valLen := m.KeyLength, m.ValueLength

	// Path 2: Hybrid Mamba/SSM + attention
	if m.SSMInnerSize > 0 && m.FullAttentionInterval > 0 {
		nAttn := (m.BlockCount + m.FullAttentionInterval - 1) / m.FullAttentionInterval
		rec := m.mambaRecurrentBytes(nParallel)
		if keyLen > 0 && valLen > 0 {
			return int64(float64(nAttn)*totalCells*float64(nKV)*(float64(keyLen)*bpeK+float64(valLen)*bpeV)) + rec
		}
		hd := m.legacyHeadDim()
		return int64(float64(nAttn)*totalCells*float64(nKV*2*hd)*bpeK) + rec
	}

	// Path 3: Sliding-Window Attention (SWA)
	if m.SlidingWindow > 0 && keyLen > 0 && valLen > 0 {
		swaLimit := m.SlidingWindow
		if kvUnified {
			swaLimit = m.SlidingWindow * slots
		}
		swaLimit += defaultUBatch
		swaCellsPerStream := padKVCells(min(cellsPerStream, swaLimit))
		swaCellsTotal := float64(swaCellsPerStream * streams)

		keyLenSWA := m.KeyLengthSWA
		if keyLenSWA <= 0 {
			keyLenSWA = keyLen
		}
		valLenSWA := m.ValueLengthSWA
		if valLenSWA <= 0 {
			valLenSWA = valLen
		}

		if len(m.SlidingWindowPattern) > 0 {
			var globalBytes, swaBytes float64
			for i := 0; i < nLayersKV; i++ {
				layerKV := float64(m.kvHeadsForLayer(i, nKV))
				isSWA := i < len(m.SlidingWindowPattern) && m.SlidingWindowPattern[i]
				if isSWA {
					swaBytes += swaCellsTotal * layerKV * (float64(keyLenSWA)*bpeK + float64(valLenSWA)*bpeV)
				} else {
					globalBytes += totalCells * layerKV * (float64(keyLen)*bpeK + float64(valLen)*bpeV)
				}
			}
			return int64(globalBytes + swaBytes)
		}

		nGlobal := max(1, nLayersKV/4)
		nSWA := nLayersKV - nGlobal
		globalPerToken := float64(nKV) * (float64(keyLen)*bpeK + float64(valLen)*bpeV)
		swaPerToken := float64(nKV) * (float64(keyLenSWA)*bpeK + float64(valLenSWA)*bpeV)
		return int64(float64(nGlobal)*totalCells*globalPerToken + float64(nSWA)*swaCellsTotal*swaPerToken)
	}

	ssmState := m.mambaRecurrentBytes(nParallel)

	// Path 4: Standard GQA with explicit key/value dimensions
	if keyLen > 0 && valLen > 0 {
		var bytesPerCell float64
		for i := 0; i < nLayersKV; i++ {
			layerKV := float64(m.kvHeadsForLayer(i, nKV))
			bytesPerCell += layerKV * (float64(keyLen)*bpeK + float64(valLen)*bpeV)
		}
		return int64(totalCells*bytesPerCell) + ssmState
	}

	// Path 5: Legacy fallback using embed // n_heads
	hd := float64(m.legacyHeadDim())
	var sumHeads int
	for i := 0; i < nLayersKV; i++ {
		sumHeads += m.kvHeadsForLayer(i, nKV)
	}
	return int64(float64(sumHeads)*(bpeK+bpeV)*hd*totalCells) + ssmState
}

func vramUsableMiB(freeMiB, totalMiB float64) float64 {
	if totalMiB > 0 {
		reserve := max((1.0-vramFitFraction)*totalMiB, min(vramReserveFloor, (1.0-vramFitFraction)*totalMiB))
		return freeMiB - reserve
	}
	return min(freeMiB*vramFitFraction, freeMiB-min(vramReserveFloor, (1.0-vramFitFraction)*freeMiB))
}

func maxContextForBudget(meta ggufMeta, budgetBytes int64, targetCtx int, cacheType string, nParallel int, kvUnified, flashAttn bool) int {
	if !meta.canEstimateKV() || budgetBytes <= 0 || targetCtx <= 0 {
		return 0
	}
	if estimateKVCacheBytes(meta, targetCtx, cacheType, nParallel, kvUnified, flashAttn) <= budgetBytes {
		return targetCtx
	}
	lo, hi := 0, targetCtx/256
	best := 0
	for lo <= hi {
		mid := (lo + hi) / 2
		ctx := mid * 256
		if ctx == 0 {
			lo = mid + 1
			continue
		}
		if estimateKVCacheBytes(meta, ctx, cacheType, nParallel, kvUnified, flashAttn) <= budgetBytes {
			best = ctx
			lo = mid + 1
		} else {
			hi = mid - 1
		}
	}
	return best
}

func launchArgs(executable, webuiDir string, model Model, settings Settings) []string {
	var gpu gpuInfo
	if settings.GPU != 0 {
		gpu = probeGPU(executable)
	}
	return launchArgsWithGPU(executable, webuiDir, model, settings, gpu)
}

func modelAlias(model Model) string {
	name := strings.TrimSpace(model.Name)
	if name == "" && model.Path != "" {
		name = filepath.Base(model.Path)
	}
	if strings.HasSuffix(strings.ToLower(name), ".gguf") {
		name = name[:len(name)-5]
	}
	return strings.TrimSpace(name)
}

const draftOverheadBytes = 300 * 1024 * 1024 // working buffer for DFlash/DFlash2 drafter

// mtpDraftNMax is the Prism MTP draft depth used for auto-wired MTP models.
const mtpDraftNMax = 2

// hasMTPTag reports whether the model file is a Prism MTP speculative-decoding
// build; the filename carries the -MTP tag (e.g. Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf).
func hasMTPTag(path string) bool {
	low := strings.ToLower(filepath.Base(path))
	return strings.Contains(low, "-mtp") || strings.Contains(low, "_mtp")
}

func normalizeModelKey(s string) string {
	s = strings.ToLower(strings.TrimSpace(s))
	s = strings.TrimSuffix(s, ".gguf")
	var b strings.Builder
	b.Grow(len(s))
	for _, r := range s {
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') {
			b.WriteRune(r)
		}
	}
	return b.String()
}

func draftStemBeforeTag(filename string) string {
	low := strings.ToLower(strings.TrimSuffix(filepath.Base(filename), filepath.Ext(filename)))
	for _, marker := range []string{"-dflash2", "_dflash2", "-dflash", "_dflash"} {
		if idx := strings.Index(low, marker); idx > 0 {
			return normalizeModelKey(low[:idx])
		}
	}
	return ""
}

func draftMatchesTarget(targetPath string, targetMeta ggufMeta, draftPath string, draftMeta ggufMeta) bool {
	if !strings.EqualFold(draftMeta.Architecture, "dflash") {
		return false
	}
	if targetMeta.EmbeddingLength > 0 && draftMeta.EmbeddingLength > 0 && targetMeta.EmbeddingLength != draftMeta.EmbeddingLength {
		return false
	}
	targetKeys := []string{
		normalizeModelKey(targetMeta.BaseName),
		normalizeModelKey(targetMeta.Name),
		normalizeModelKey(filepath.Base(targetPath)),
	}
	draftBases := []string{
		normalizeModelKey(draftMeta.BaseModelName),
		draftStemBeforeTag(draftMeta.BaseName),
		draftStemBeforeTag(draftMeta.Name),
		draftStemBeforeTag(draftPath),
	}
	for _, db := range draftBases {
		if len(db) < 3 {
			continue
		}
		for _, tk := range targetKeys {
			if tk == "" {
				continue
			}
			if tk == db || strings.HasPrefix(tk, db) {
				return true
			}
		}
	}
	return false
}

func findMatchingDraft(targetPath string, targetMeta ggufMeta) (matchedDraft, bool) {
	if targetPath == "" {
		return matchedDraft{}, false
	}
	modelDir := filepath.Dir(targetPath)
	dirs := []string{
		filepath.Join(modelDir, "drafts"),
		filepath.Join(filepath.Dir(modelDir), "drafts"),
	}
	var best matchedDraft
	found := false
	seen := map[string]bool{}
	for _, dir := range dirs {
		cleanDir := filepath.Clean(dir)
		if seen[cleanDir] {
			continue
		}
		seen[cleanDir] = true
		entries, err := os.ReadDir(cleanDir)
		if err != nil {
			continue
		}
		for _, e := range entries {
			if e.IsDir() || !strings.EqualFold(filepath.Ext(e.Name()), ".gguf") {
				continue
			}
			p := filepath.Join(cleanDir, e.Name())
			dMeta, err := readGGUFMeta(p)
			if err != nil || !draftMatchesTarget(targetPath, targetMeta, p, dMeta) {
				continue
			}
			fi, err := e.Info()
			if err != nil {
				continue
			}
			specType := "draft-dflash"
			if dMeta.DFlashSelectorRank > 0 || dMeta.DFlashSelectorTopK > 0 {
				specType = "draft-dflash2"
			}
			nMax := 0
			if dMeta.DFlashBlockSize > 1 {
				nMax = dMeta.DFlashBlockSize - 1
			}
			cand := matchedDraft{
				Path:      p,
				Size:      fi.Size(),
				SpecType:  specType,
				DraftNMax: nMax,
			}
			// Prefer DFlash2 over DFlash, and among ties prefer larger (higher-precision) drafter.
			if !found ||
				(cand.SpecType == "draft-dflash2" && best.SpecType != "draft-dflash2") ||
				(cand.SpecType == best.SpecType && cand.Size > best.Size) {
				best = cand
				found = true
			}
		}
	}
	return best, found
}

func launchArgsWithGPU(executable, webuiDir string, model Model, settings Settings, gpu gpuInfo) []string {
	meta, metaErr := readGGUFMeta(model.Path)
	hasMeta := metaErr == nil && meta.canEstimateKV()

	modelSize := model.Size
	if modelSize <= 0 && model.Path != "" {
		if fi, err := os.Stat(model.Path); err == nil {
			modelSize = fi.Size()
		}
	}

	var draft matchedDraft
	hasDraft := false
	if hasMeta {
		draft, hasDraft = findMatchingDraft(model.Path, meta)
	}

	ctx := settings.Context
	threads := settings.Threads
	parallel := settings.Parallel
	cache := strings.ToLower(strings.TrimSpace(settings.CacheType))
	flash := strings.ToLower(strings.TrimSpace(settings.FlashAttention))
	if cache == "auto" {
		cache = ""
	}
	if flash == "auto" {
		flash = ""
	}

	useGPU := gpu.Available && settings.GPU != 0
	fullOffload := false
	kvUnified := false

	// Determine target context from GGUF metadata (Unsloth caps Auto at 131,072).
	autoTarget := fallbackCtx
	if hasMeta && meta.ContextLength > 0 {
		autoTarget = min(meta.ContextLength, autoTargetCtx)
	}

	if useGPU {
		if parallel == 0 {
			parallel = 4
		}
		kvUnified = parallel > 1
		if flash == "" {
			flash = "on"
		}
		faOn := flash != "off"

		usableMiB := vramUsableMiB(float64(gpu.FreeMiB), float64(gpu.TotalMiB)) - pipelineOverhead
		kvBudgetBytes := int64(usableMiB*1024*1024) - modelSize
		if hasDraft {
			draftReserve := draft.Size + draftOverheadBytes
			if kvBudgetBytes-draftReserve > 0 {
				kvBudgetBytes -= draftReserve
			} else {
				hasDraft = false
			}
		}

		if hasMeta && modelSize > 0 && kvBudgetBytes > 0 {
			// Unsloth KV stepping: if cache is auto, compare f16 vs q8_0 reach against autoTarget.
			if cache == "" {
				f16Ctx := maxContextForBudget(meta, kvBudgetBytes, autoTarget, "f16", parallel, kvUnified, faOn)
				q8Ctx := maxContextForBudget(meta, kvBudgetBytes, autoTarget, "q8_0", parallel, kvUnified, faOn)
				if f16Ctx >= autoTarget {
					// f16 already reaches target; keep default f16.
					if ctx == 0 {
						ctx = f16Ctx
					}
					fullOffload = true
				} else if faOn && q8Ctx > f16Ctx && q8Ctx >= fitMinCtx {
					cache = "q8_0"
					if ctx == 0 {
						ctx = q8Ctx
					}
					fullOffload = true
				} else if f16Ctx >= fitMinCtx {
					if ctx == 0 {
						ctx = f16Ctx
					}
					fullOffload = true
				}
			} else {
				planned := maxContextForBudget(meta, kvBudgetBytes, autoTarget, cache, parallel, kvUnified, faOn)
				if planned >= fitMinCtx {
					if ctx == 0 {
						ctx = planned
					}
					fullOffload = true
				}
			}
		}
		if hasDraft && !fullOffload {
			hasDraft = false
		}
	}

	if ctx == 0 {
		if hasMeta && meta.ContextLength > 0 {
			ctx = min(meta.ContextLength, fitMinCtx)
		} else {
			ctx = fallbackCtx
		}
	}

	if threads == 0 && fullOffload && runtime.GOOS == "windows" {
		threads = 2
	}

	args := []string{
		"--model", model.Path,
		"--host", normalizeHost(settings.Host),
		"--port", strconv.Itoa(settings.Port),
		"--ctx-size", strconv.Itoa(ctx),
		"--n-gpu-layers", strconv.Itoa(settings.GPU),
	}
	if alias := modelAlias(model); alias != "" {
		args = append(args, "--alias", alias)
	}
	if threads > 0 {
		args = append(args, "--threads", strconv.Itoa(threads))
	}
	if parallel > 0 {
		args = append(args, "--parallel", strconv.Itoa(parallel))
	}
	if kvUnified {
		args = append(args, "--kv-unified")
	}
	if cache != "" {
		args = append(args, "--cache-type-k", cache, "--cache-type-v", cache)
	}
	if flash != "" {
		args = append(args, "--flash-attn", flash)
	}
	if fullOffload {
		args = append(args, "--fit", "off", "--no-context-shift", "--ctx-checkpoints", strconv.Itoa(defaultCheckpts))
		if runtime.GOOS == "windows" {
			args = append(args, "--cache-ram", "0")
		}
	}
	if hasMeta {
		if hasDraft {
			args = append(args, "--spec-draft-model", draft.Path, "--spec-type", draft.SpecType)
			if draft.DraftNMax > 0 {
				args = append(args, "--spec-draft-n-max", strconv.Itoa(draft.DraftNMax))
			}
			if useGPU {
				args = append(args, "--spec-draft-ngl", strconv.Itoa(settings.GPU))
			}
		} else if hasMTPTag(model.Path) {
			args = append(args, "--spec-type", "draft-mtp", "--spec-draft-n-max", strconv.Itoa(mtpDraftNMax), "--spec-draft-n-min", "0", "--spec-draft-p-min", "0")
		} else {
			args = append(args, "--spec-default")
		}
		args = append(args, "--metrics")
		if meta.HasChatTemplate {
			args = append(args, "--jinja")
		}
		if meta.SupportsReasoning {
			args = append(args, "--reasoning", "on")
		}
	}
	if webuiDir != "" && fileExists(filepath.Join(webuiDir, "index.html")) {
		args = append(args, "--path", webuiDir)
	}
	if strings.EqualFold(filepath.Base(executable), "llama.exe") || strings.EqualFold(filepath.Base(executable), "llama") {
		args = append([]string{"serve"}, args...)
	}
	return args
}
