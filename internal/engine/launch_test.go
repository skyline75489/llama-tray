package engine

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strconv"
	"strings"
	"testing"
)

func option(args []string, key string) string {
	for i, v := range args {
		if v == key && i+1 < len(args) {
			return args[i+1]
		}
	}
	return ""
}

func hasFlag(args []string, flag string) bool {
	for _, v := range args {
		if v == flag {
			return true
		}
	}
	return false
}

func writeGGUFHeader(t *testing.T, path string, arch string, kvs map[string]any) {
	t.Helper()
	var buf bytes.Buffer
	buf.WriteString("GGUF")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(3))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(0))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(len(kvs)+1))

	writeStr := func(s string) {
		_ = binary.Write(&buf, binary.LittleEndian, uint64(len(s)))
		buf.WriteString(s)
	}
	writeKV := func(k string, v any) {
		writeStr(k)
		switch val := v.(type) {
		case string:
			_ = binary.Write(&buf, binary.LittleEndian, uint32(ggufTypeStr))
			writeStr(val)
		case uint32:
			_ = binary.Write(&buf, binary.LittleEndian, uint32(ggufTypeU32))
			_ = binary.Write(&buf, binary.LittleEndian, val)
		case []bool:
			_ = binary.Write(&buf, binary.LittleEndian, uint32(ggufTypeArr))
			_ = binary.Write(&buf, binary.LittleEndian, uint32(ggufTypeBol))
			_ = binary.Write(&buf, binary.LittleEndian, uint64(len(val)))
			for _, b := range val {
				if b {
					buf.WriteByte(1)
				} else {
					buf.WriteByte(0)
				}
			}
		default:
			t.Fatalf("unsupported test kv type %T", v)
		}
	}
	writeKV("general.architecture", arch)
	for k, v := range kvs {
		writeKV(k, v)
	}
	if err := os.WriteFile(path, buf.Bytes(), 0644); err != nil {
		t.Fatal(err)
	}
}

func TestParseDeviceList(t *testing.T) {
	out := "Available devices:\n  CUDA0: NVIDIA GeForce GTX 1060 (6143 MiB, 5199 MiB free)\n"
	g := parseDeviceList(out)
	if !g.Available || g.TotalMiB != 6143 || g.FreeMiB != 5199 || !strings.Contains(g.Name, "GTX 1060") {
		t.Fatalf("unexpected gpu: %+v", g)
	}
	if g2 := parseDeviceList("Available devices:\n  CPU: Intel\n"); g2.Available {
		t.Fatalf("unexpected gpu for CPU-only: %+v", g2)
	}
}

func TestDynamicPlannerSWAAndKVStep(t *testing.T) {
	// Mirrors a 36-layer SWA model (27 SWA + 9 global, 4 KV heads, 256 head dim, 1M ctx) on a 6 GB GPU.
	pattern := make([]bool, 36)
	for i := range pattern {
		pattern[i] = (i+1)%4 != 0 // 27 true (SWA), 9 false (global)
	}
	p := filepath.Join(t.TempDir(), "test-swa.gguf")
	writeGGUFHeader(t, p, "testarch", map[string]any{
		"testarch.block_count":                      uint32(36),
		"testarch.context_length":                   uint32(1048576),
		"testarch.embedding_length":                 uint32(2560),
		"testarch.attention.head_count":             uint32(16),
		"testarch.attention.head_count_kv":          uint32(4),
		"testarch.attention.key_length":             uint32(256),
		"testarch.attention.value_length":           uint32(256),
		"testarch.attention.sliding_window":         uint32(512),
		"testarch.attention.sliding_window_pattern": pattern,
		"tokenizer.chat_template":                   "{% if enable_thinking %}<think>{% endif %}",
	})

	// Model size 2.21 GiB on 6143 MiB GPU with 6029 MiB free (same as Unsloth pre-check).
	model := Model{ID: "local:test-swa.gguf", Path: p, Size: 2376046080}
	gpu := gpuInfo{Available: true, Name: "GTX 1060", TotalMiB: 6143, FreeMiB: 6029}
	args := launchArgsWithGPU("llama-server.exe", "", model, Defaults(), gpu)

	ctxVal, err := strconv.Atoi(option(args, "--ctx-size"))
	if err != nil || ctxVal < 90000 || ctxVal > 131072 {
		t.Fatalf("expected dynamically planned context ~100k-131k, got %q (args=%v)", option(args, "--ctx-size"), args)
	}
	for k, want := range map[string]string{
		"--parallel":        "4",
		"--flash-attn":      "on",
		"--cache-type-k":    "q8_0",
		"--cache-type-v":    "q8_0",
		"--fit":             "off",
		"--ctx-checkpoints": "8",
		"--reasoning":       "on",
		"--n-gpu-layers":    "-1",
	} {
		if got := option(args, k); got != want {
			t.Errorf("%s = %q, want %q: %v", k, got, want, args)
		}
	}
	if runtime.GOOS == "windows" {
		if got := option(args, "--threads"); got != "2" {
			t.Errorf("--threads = %q, want 2", got)
		}
		if got := option(args, "--cache-ram"); got != "0" {
			t.Errorf("--cache-ram = %q, want 0", got)
		}
	}
	for _, flag := range []string{"--no-context-shift", "--kv-unified", "--spec-default", "--jinja", "--metrics"} {
		if !hasFlag(args, flag) {
			t.Errorf("missing %s: %v", flag, args)
		}
	}
}

func TestDynamicPlannerKeepsF16WhenPlentyOfVRAM(t *testing.T) {
	p := filepath.Join(t.TempDir(), "small-gqa.gguf")
	writeGGUFHeader(t, p, "llama", map[string]any{
		"llama.block_count":             uint32(16),
		"llama.context_length":          uint32(32768),
		"llama.embedding_length":        uint32(2048),
		"llama.attention.head_count":    uint32(16),
		"llama.attention.head_count_kv": uint32(4),
		"llama.attention.key_length":    uint32(128),
		"llama.attention.value_length":  uint32(128),
	})
	model := Model{ID: "local:small-gqa.gguf", Path: p, Size: 1024 * 1024 * 1024}
	gpu := gpuInfo{Available: true, Name: "RTX 4090", TotalMiB: 24576, FreeMiB: 23000}
	args := launchArgsWithGPU("llama-server.exe", "", model, Defaults(), gpu)

	if got := option(args, "--ctx-size"); got != "32768" {
		t.Fatalf("expected full model ctx 32768, got %q", got)
	}
	if got := option(args, "--cache-type-k"); got != "" {
		t.Fatalf("expected default f16 (no cache-type override) when f16 fits target, got %q", got)
	}
	if got := option(args, "--fit"); got != "off" {
		t.Fatalf("expected --fit off when model fits VRAM, got %q", got)
	}
}

func TestLaunchOverridesAndFallback(t *testing.T) {
	p := filepath.Join(t.TempDir(), "override.gguf")
	writeGGUFHeader(t, p, "llama", map[string]any{
		"llama.block_count":             uint32(16),
		"llama.context_length":          uint32(131072),
		"llama.attention.head_count":    uint32(16),
		"llama.attention.head_count_kv": uint32(4),
		"llama.attention.key_length":    uint32(128),
		"llama.attention.value_length":  uint32(128),
	})
	s := Defaults()
	s.Context = 8192
	s.Threads = 3
	s.Parallel = 2
	s.CacheType = "f16"
	s.FlashAttention = "off"

	model := Model{Path: p, Size: 1024 * 1024 * 1024}
	gpu := gpuInfo{Available: true, TotalMiB: 8192, FreeMiB: 7500}
	args := launchArgsWithGPU("llama-server.exe", "", model, s, gpu)
	for k, want := range map[string]string{
		"--ctx-size":     "8192",
		"--threads":      "3",
		"--parallel":     "2",
		"--flash-attn":   "off",
		"--cache-type-k": "f16",
		"--cache-type-v": "f16",
	} {
		if got := option(args, k); got != want {
			t.Errorf("%s = %q, want %q", k, got, want)
		}
	}
	if got := launchArgsWithGPU("llama.exe", "", model, s, gpu); !reflect.DeepEqual(got[:1], []string{"serve"}) {
		t.Fatalf("%v", got)
	}

	// Non-GGUF / missing file with no GPU falls back cleanly to 4096 without --fit off
	args = launchArgsWithGPU("llama-server.exe", "", Model{Path: "missing.gguf"}, Defaults(), gpuInfo{})
	if got := option(args, "--ctx-size"); got != "4096" {
		t.Fatalf("generic context: %s", got)
	}
	if got := option(args, "--fit"); got != "" {
		t.Fatalf("generic fit: %s", got)
	}

	// WebUI --path is emitted only when webui/index.html exists
	webui := filepath.Join(t.TempDir(), "webui")
	if err := os.MkdirAll(webui, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(webui, "index.html"), []byte("<!doctype html>"), 0644); err != nil {
		t.Fatal(err)
	}
	args = launchArgsWithGPU("llama-server.exe", webui, Model{Path: "missing.gguf"}, Defaults(), gpuInfo{})
	if got := option(args, "--path"); got != webui {
		t.Fatalf("--path = %q, want %q", got, webui)
	}
	if got := option(args, "--alias"); got != "missing" {
		t.Fatalf("--alias = %q, want missing", got)
	}
	args = launchArgsWithGPU("llama-server.exe", "", Model{Name: "Spark-X2.6-4B-IQ4_XS.gguf", Path: `C:\models\Spark-X2.6-4B-IQ4_XS.gguf`}, Defaults(), gpuInfo{})
	if got := option(args, "--alias"); got != "Spark-X2.6-4B-IQ4_XS" {
		t.Fatalf("--alias = %q, want Spark-X2.6-4B-IQ4_XS", got)
	}
}

func TestLaunchSettingValidation(t *testing.T) {
	m := New(t.TempDir())
	for _, s := range []Settings{
		{Host: "not a host!", Port: 8080, Context: 0},
		{Host: "http://0.0.0.0", Port: 8080, Context: 0},
		{Port: 8080, Context: 0, Parallel: 65},
		{Port: 8080, Context: 0, CacheType: "invalid"},
		{Port: 8080, Context: 0, FlashAttention: "invalid"},
	} {
		if err := m.Save(s); err == nil {
			t.Fatalf("accepted %+v", s)
		}
	}
	s := Defaults()
	s.Host = "0.0.0.0"
	s.Context = 0
	s.Parallel = 4
	s.CacheType = "q8_0"
	s.FlashAttention = "on"
	if err := m.Save(s); err != nil {
		t.Fatal(err)
	}
	if got := New(m.dir).Snapshot().Settings; got.Host != "0.0.0.0" || got.Context != 0 || got.Parallel != 4 || got.CacheType != "q8_0" || got.FlashAttention != "on" {
		t.Fatalf("%+v", got)
	}
	if args := launchArgsWithGPU("llama-server.exe", "", Model{Path: "missing.gguf"}, s, gpuInfo{}); option(args, "--host") != "0.0.0.0" {
		t.Fatalf("expected --host 0.0.0.0, got %v", args)
	}
	if got := ClientHost("0.0.0.0"); got != "127.0.0.1" {
		t.Fatalf("ClientHost(0.0.0.0) = %q, want 127.0.0.1", got)
	}
}

func TestInstalledModelsPlanner(t *testing.T) {
	cfg, err := os.UserConfigDir()
	if err != nil {
		t.Skip("no user config dir")
	}
	modelsDir := filepath.Join(cfg, "Llama Tray", "models")
	entries, err := os.ReadDir(modelsDir)
	if err != nil || len(entries) == 0 {
		t.Skip("no installed models in app data")
	}
	gpu := gpuInfo{Available: true, Name: "NVIDIA GeForce GTX 1060", TotalMiB: 6143, FreeMiB: 6029}
	for _, e := range entries {
		if e.IsDir() || !strings.EqualFold(filepath.Ext(e.Name()), ".gguf") {
			continue
		}
		p := filepath.Join(modelsDir, e.Name())
		fi, err := e.Info()
		if err != nil {
			t.Fatal(err)
		}
		meta, err := readGGUFMeta(p)
		if err != nil {
			t.Fatalf("%s: readGGUFMeta failed: %v", e.Name(), err)
		}
		args := launchArgsWithGPU("llama-server.exe", "", Model{ID: "local:" + e.Name(), Name: e.Name(), Path: p, Size: fi.Size()}, Defaults(), gpu)
		t.Logf("%s: arch=%s layers=%d kv=%d ctx_train=%d swa=%d -> ctx=%s cache=%s fa=%s fit=%s threads=%s parallel=%s reasoning=%s spec=%s draft=%s nmax=%s",
			e.Name(), meta.Architecture, meta.BlockCount, meta.HeadCountKV, meta.ContextLength, meta.SlidingWindow,
			option(args, "--ctx-size"), option(args, "--cache-type-k"), option(args, "--flash-attn"),
			option(args, "--fit"), option(args, "--threads"), option(args, "--parallel"), option(args, "--reasoning"),
			option(args, "--spec-type"), filepath.Base(option(args, "--spec-draft-model")), option(args, "--spec-draft-n-max"))
		if fi.Size() < 4*1024*1024*1024 {
			if option(args, "--fit") != "off" {
				t.Errorf("%s: expected full GPU offload (--fit off), args=%v", e.Name(), args)
			}
			cache := option(args, "--cache-type-k")
			ctx := option(args, "--ctx-size")
			if cache != "q8_0" && !(cache == "" && ctx == "131072") {
				t.Errorf("%s: expected q8_0 KV step or full 131072 f16 ctx on 6GB GPU, got cache=%q ctx=%q", e.Name(), cache, ctx)
			}
		} else {
			if option(args, "--fit") != "" {
				t.Errorf("%s: expected auto-fit for >4GB model on 6GB GPU, got --fit %q", e.Name(), option(args, "--fit"))
			}
			if option(args, "--ctx-size") != "8192" {
				t.Errorf("%s: expected 8192 fallback ctx for hybrid offload, got %q", e.Name(), option(args, "--ctx-size"))
			}
		}
	}
}

func TestAutoWireMTP(t *testing.T) {
	root := t.TempDir()
	mtpPath := filepath.Join(root, "Alpha-2B-PQ2_0-MTP-Q8_0.gguf")
	writeGGUFHeader(t, mtpPath, "alpha", map[string]any{
		"general.name":                 "Alpha 2B",
		"alpha.context_length":         uint32(131072),
		"alpha.block_count":            uint32(24),
		"alpha.embedding_length":       uint32(2048),
		"alpha.attention.head_count":   uint32(16),
		"alpha.attention.head_count_kv": uint32(4),
		"alpha.attention.key_length":   uint32(128),
		"alpha.attention.value_length": uint32(128),
	})
	plainPath := filepath.Join(root, "Beta-2B-Q8_0.gguf")
	writeGGUFHeader(t, plainPath, "beta", map[string]any{
		"general.name":                 "Beta 2B",
		"beta.context_length":          uint32(131072),
		"beta.block_count":             uint32(24),
		"beta.embedding_length":        uint32(2048),
		"beta.attention.head_count":    uint32(16),
		"beta.attention.head_count_kv": uint32(4),
		"beta.attention.key_length":    uint32(128),
		"beta.attention.value_length":  uint32(128),
	})
	gpu := gpuInfo{Available: true, Name: "Test GPU", TotalMiB: 6144, FreeMiB: 5800}

	args := launchArgsWithGPU("llama-server.exe", "", Model{
		ID: "local:Alpha-2B-PQ2_0-MTP-Q8_0.gguf", Name: "Alpha-2B-PQ2_0-MTP-Q8_0.gguf", Path: mtpPath, Size: 1800 * 1024 * 1024,
	}, Defaults(), gpu)
	if option(args, "--spec-type") != "draft-mtp" {
		t.Fatalf("expected draft-mtp, got %q (args=%v)", option(args, "--spec-type"), args)
	}
	if option(args, "--spec-draft-n-max") != "2" {
		t.Fatalf("expected --spec-draft-n-max 2, got %q", option(args, "--spec-draft-n-max"))
	}
	if option(args, "--spec-draft-n-min") != "0" || option(args, "--spec-draft-p-min") != "0" {
		t.Fatalf("expected draft n-min/p-min 0, got %q/%q", option(args, "--spec-draft-n-min"), option(args, "--spec-draft-p-min"))
	}
	if hasFlag(args, "--spec-default") {
		t.Fatalf("expected --spec-default omitted for MTP model: %v", args)
	}
	if hasFlag(args, "--spec-draft-model") {
		t.Fatalf("MTP models must not wire a separate draft model: %v", args)
	}

	// Plain model keeps --spec-default and no MTP flags.
	otherArgs := launchArgsWithGPU("llama-server.exe", "", Model{
		ID: "local:Beta-2B-Q8_0.gguf", Name: "Beta-2B-Q8_0.gguf", Path: plainPath, Size: 1800 * 1024 * 1024,
	}, Defaults(), gpu)
	if !hasFlag(otherArgs, "--spec-default") {
		t.Fatalf("expected --spec-default for plain model: %v", otherArgs)
	}
	if option(otherArgs, "--spec-type") != "" {
		t.Fatalf("expected no --spec-type for plain model: %v", otherArgs)
	}
}

func TestAutoWireDFlashDraft(t *testing.T) {
	root := t.TempDir()
	modelsDir := filepath.Join(root, "models")
	draftsDir := filepath.Join(root, "drafts")
	if err := os.MkdirAll(modelsDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(draftsDir, 0o755); err != nil {
		t.Fatal(err)
	}

	targetPath := filepath.Join(modelsDir, "Alpha-2B-Q8_0.gguf")
	writeGGUFHeader(t, targetPath, "alpha", map[string]any{
		"general.name":                   "Alpha 2B",
		"general.basename":               "Alpha-2B",
		"alpha.context_length":           uint32(131072),
		"alpha.block_count":              uint32(24),
		"alpha.embedding_length":         uint32(2048),
		"alpha.attention.head_count":     uint32(16),
		"alpha.attention.head_count_kv":  uint32(4),
		"alpha.attention.key_length":     uint32(128),
		"alpha.attention.value_length":   uint32(128),
		"alpha.attention.sliding_window": uint32(512),
		"tokenizer.chat_template":        "<think>",
	})

	otherPath := filepath.Join(modelsDir, "Beta-3B-Q4_K_M.gguf")
	writeGGUFHeader(t, otherPath, "beta", map[string]any{
		"general.name":                 "Beta 3B",
		"general.basename":             "Beta-3B",
		"beta.context_length":          uint32(131072),
		"beta.block_count":             uint32(24),
		"beta.embedding_length":        uint32(2048),
		"beta.attention.head_count":    uint32(16),
		"beta.attention.head_count_kv": uint32(4),
		"beta.attention.key_length":    uint32(128),
		"beta.attention.value_length":  uint32(128),
	})

	draftPath := filepath.Join(draftsDir, "Alpha-2B-DFlash2-Q8_0.gguf")
	writeGGUFHeader(t, draftPath, "dflash", map[string]any{
		"general.base_model.0.name": "Alpha-2B",
		"dflash.embedding_length":   uint32(2048),
		"dflash.block_size":         uint32(16),
		"dflash.selector_rank":      uint32(64),
	})

	gpu := gpuInfo{Available: true, Name: "Test GPU", TotalMiB: 6144, FreeMiB: 5800}
	args := launchArgsWithGPU("llama-server.exe", "", Model{
		ID:   "local:Alpha-2B-Q8_0.gguf",
		Name: "Alpha-2B-Q8_0.gguf",
		Path: targetPath,
		Size: 1800 * 1024 * 1024,
	}, Defaults(), gpu)

	if option(args, "--spec-draft-model") != draftPath {
		t.Fatalf("expected auto-wired draft %q, got %q (args=%v)", draftPath, option(args, "--spec-draft-model"), args)
	}
	if option(args, "--spec-type") != "draft-dflash2" {
		t.Fatalf("expected draft-dflash2, got %q", option(args, "--spec-type"))
	}
	if option(args, "--spec-draft-n-max") != "15" {
		t.Fatalf("expected --spec-draft-n-max 15, got %q", option(args, "--spec-draft-n-max"))
	}
	if option(args, "--spec-draft-ngl") != "-1" {
		t.Fatalf("expected --spec-draft-ngl -1, got %q", option(args, "--spec-draft-ngl"))
	}
	if hasFlag(args, "--spec-default") {
		t.Fatalf("expected --spec-default to be omitted when DFlash2 draft is wired: %v", args)
	}

	// Non-matching target must not receive Alpha's drafter.
	otherArgs := launchArgsWithGPU("llama-server.exe", "", Model{
		ID:   "local:Beta-3B-Q4_K_M.gguf",
		Name: "Beta-3B-Q4_K_M.gguf",
		Path: otherPath,
		Size: 2000 * 1024 * 1024,
	}, Defaults(), gpu)
	if option(otherArgs, "--spec-draft-model") != "" {
		t.Fatalf("unexpected draft wired to non-matching model: %v", otherArgs)
	}
	if !hasFlag(otherArgs, "--spec-default") {
		t.Fatalf("expected --spec-default for non-matching model: %v", otherArgs)
	}
}
