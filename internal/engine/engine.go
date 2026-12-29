package engine

import (
	"archive/zip"
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

type Model struct {
	ID          string `json:"id"`
	Name        string `json:"name"`
	Description string `json:"description"`
	URL         string `json:"url"`
	Size        int64  `json:"size"`
	Path        string `json:"path"`
	Downloaded  int64  `json:"-"`
	Status      string `json:"-"`
}

var Catalog = []Model{
	{ID: "ggml-org/gemma-3-1b-it-GGUF:Q4_K_M", Name: "Gemma 3 1B", Description: "Lightweight everyday assistant · Q4_K_M · about 0.8 GB", URL: "https://huggingface.co/ggml-org/gemma-3-1b-it-GGUF/resolve/main/gemma-3-1b-it-Q4_K_M.gguf?download=true"},
	{ID: "unsloth/Qwen3.5-4B-GGUF:Q4_K_M", Name: "Qwen3.5 4B", Description: "Hybrid linear attention · long context · Q4_K_M · about 2.7 GB", URL: "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf?download=true"},
	{ID: "IFM/K2-Horizon-3.7B-GGUF:Q4_K_M", Name: "K2 Horizon 3.7B", Description: "Compact reasoning & coding · Q4_K_M · about 3.2 GB", URL: "https://huggingface.co/IFM/K2-Horizon-3.7B-GGUF/resolve/main/K2-Horizon-4B-Q4_K_M.gguf?download=true"},
	{ID: "OpenBMB/MiniCPM5-15B-A2.5B-GGUF:Q4_K_M", Name: "MiniCPM5 15B A2.5B", Description: "Sparse MoE agent & reasoning · Q4_K_M · about 8.5 GB", URL: "https://huggingface.co/OpenBMB/MiniCPM5-15B-A2.5B-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Q4_K_M.gguf?download=true"},
}

type Settings struct {
	Executable     string `json:"executable"`
	Runtime        string `json:"runtime"`
	ModelsDir      string `json:"modelsDir"`
	DownloadSource string `json:"downloadSource"`
	Host           string `json:"host"`
	Port           int    `json:"port"`
	Context        int    `json:"context"`
	Threads        int    `json:"threads"`
	GPU            int    `json:"gpu"`
	Parallel       int    `json:"parallel"`
	CacheType      string `json:"cacheType"`
	FlashAttention string `json:"flashAttention"`
	Startup        bool   `json:"startup"`
	Selected       string `json:"selected"`
}

func Defaults() Settings {
	return Settings{DownloadSource: "huggingface", Host: "127.0.0.1", Port: 8080, Context: 0, Threads: 0, GPU: -1}
}

// NormalizeRuntime maps the llama.cpp build selection to a known value.
// "auto" uses the llama-tray-managed runtime; "custom" uses an explicit
// llama-server.exe path (any compatible llama.cpp build).
func NormalizeRuntime(s string) string {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "custom":
		return "custom"
	default:
		return "auto"
	}
}

func normalizeDownloadSource(src string) string {
	switch strings.ToLower(strings.TrimSpace(src)) {
	case "modelscope":
		return "modelscope"
	default:
		return "huggingface"
	}
}

// ResolveDownloadURL rewrites Hugging Face resolve URLs to ModelScope when source is "modelscope".
func ResolveDownloadURL(rawURL, source string) string {
	if normalizeDownloadSource(source) != "modelscope" {
		return rawURL
	}
	u, err := url.Parse(rawURL)
	if err != nil || !strings.EqualFold(u.Hostname(), "huggingface.co") {
		return rawURL
	}
	// /<owner>/<repo>/resolve/<rev>/<file...> -> /models/<owner>/<repo>/resolve/master/<file...>
	parts := strings.SplitN(strings.TrimPrefix(u.Path, "/"), "/", 5)
	if len(parts) < 5 || parts[2] != "resolve" {
		return rawURL
	}
	rev := parts[3]
	if rev == "main" {
		rev = "master"
	}
	return fmt.Sprintf("https://modelscope.cn/models/%s/%s/resolve/%s/%s", parts[0], parts[1], rev, parts[4])
}

func normalizeHost(h string) string {
	h = strings.TrimSpace(h)
	if h == "" {
		return "127.0.0.1"
	}
	return h
}

// ClientHost returns a loopback/reachable host for local HTTP calls and browser links.
func ClientHost(bindHost string) string {
	switch normalizeHost(bindHost) {
	case "0.0.0.0":
		return "127.0.0.1"
	case "::":
		return "::1"
	default:
		return normalizeHost(bindHost)
	}
}

type Snapshot struct {
	Models         []Model
	Settings       Settings
	Runtime        string
	RuntimeStatus  string
	Active         string
	ServerStatus   string
	WebUIAvailable bool
	Error          string
	Downloading    string
	Downloaded     int64
	Total          int64
	DownloadError  string
}
type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type Manager struct {
	mu                                                                                  sync.Mutex
	dir                                                                                 string
	models                                                                              []Model
	settings                                                                            Settings
	runtime, runtimeStatus, active, serverStatus, lastError, downloading, downloadError string
	downloaded, total                                                                   int64
	changed                                                                             chan struct{}
	downloadCancel                                                                      context.CancelFunc
	process                                                                             *exec.Cmd
	processStop                                                                         context.CancelFunc
	processDone                                                                         chan struct{}
	client                                                                              *http.Client
	runtimeBusy                                                                         bool
	generation                                                                          int
	downloadGeneration                                                                  int
	suppress                                                                            bool
	webUIAvailable                                                                      bool
}

func New(dir string) *Manager {
	m := &Manager{dir: dir, settings: Defaults(), changed: make(chan struct{}, 1), client: &http.Client{}}
	_ = os.MkdirAll(dir, 0755)
	m.settings.ModelsDir = filepath.Join(dir, "models")
	m.settings.Executable = filepath.Join(dir, "runtime")
	_ = os.MkdirAll(m.settings.ModelsDir, 0755)
	data, err := os.ReadFile(filepath.Join(dir, "settings.json"))
	if err != nil || len(data) == 0 {
		m.settings.GPU = -1
	}
	if err == nil {
		_ = json.Unmarshal(data, &m.settings)
	}
	if m.settings.ModelsDir == "" {
		m.settings.ModelsDir = filepath.Join(dir, "models")
	}
	m.settings.DownloadSource = normalizeDownloadSource(m.settings.DownloadSource)
	m.settings.Runtime = NormalizeRuntime(m.settings.Runtime)
	if m.settings.Host == "" {
		m.settings.Host = "127.0.0.1"
	}
	if m.settings.Port == 0 {
		m.settings.Port = 8080
	}
	data, err = os.ReadFile(filepath.Join(dir, "models.json"))
	if err == nil {
		_ = json.Unmarshal(data, &m.models)
	}
	m.scan()
	m.runtimeStatus = "Not installed"
	if p := m.findRuntime(); p != "" {
		m.runtime = p
		m.runtimeStatus = "Ready"
	}
	return m
}
func (m *Manager) notify() {
	select {
	case m.changed <- struct{}{}:
	default:
	}
}
func (m *Manager) Changes() <-chan struct{} { return m.changed }
func (m *Manager) Snapshot() Snapshot {
	m.mu.Lock()
	defer m.mu.Unlock()
	ms := make([]Model, len(m.models))
	copy(ms, m.models)
	for i := range ms {
		if ms[i].ID == m.downloading {
			ms[i].Status = "Downloading"
			ms[i].Downloaded = m.downloaded
			if m.total > 0 {
				ms[i].Size = m.total
			}
		} else if ms[i].Path != "" {
			ms[i].Status = "Installed"
		} else {
			ms[i].Status = "Available"
		}
	}
	sortModels(ms, m.active, m.downloading)
	return Snapshot{ms, m.settings, m.runtime, m.runtimeStatus, m.active, m.serverStatus, m.webUIAvailable, m.lastError, m.downloading, m.downloaded, m.total, m.downloadError}
}
func (m *Manager) Save(s Settings) error {
	src := strings.ToLower(strings.TrimSpace(s.DownloadSource))
	if src != "" && src != "huggingface" && src != "modelscope" {
		return errors.New("download source must be huggingface or modelscope")
	}
	s.DownloadSource = normalizeDownloadSource(src)
	s.Runtime = NormalizeRuntime(s.Runtime)
	s.Host = normalizeHost(s.Host)
	if !strings.EqualFold(s.Host, "localhost") && net.ParseIP(s.Host) == nil {
		return errors.New("listen address must be a valid IP (e.g. 127.0.0.1 or 0.0.0.0) or localhost")
	}
	if s.Port < 1024 || s.Port > 65535 {
		return errors.New("port must be between 1024 and 65535")
	}
	if s.Context < 0 || (s.Context > 0 && s.Context < 256) || s.Context > 1048576 {
		return errors.New("context must be 0 (auto) or between 256 and 1048576")
	}
	if s.Parallel < 0 || s.Parallel > 64 {
		return errors.New("parallel slots must be between 0 and 64")
	}
	if s.CacheType != "" {
		switch strings.ToLower(s.CacheType) {
		case "auto", "f16", "f32", "bf16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "iq4_nl":
		default:
			return errors.New("invalid KV cache type; use auto, f16, f32, bf16, q8_0, q5_1, q5_0, q4_1, q4_0 or iq4_nl")
		}
	}
	if s.FlashAttention != "" {
		switch strings.ToLower(s.FlashAttention) {
		case "auto", "on", "off":
		default:
			return errors.New("flash attention must be auto, on or off")
		}
	}
	if s.Threads < 0 || s.Threads > 256 {
		return errors.New("threads must be between 0 and 256")
	}
	if s.GPU < -1 || s.GPU > 128 {
		return errors.New("GPU layers must be between -1 and 128")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	old := m.settings
	if s.ModelsDir == "" {
		s.ModelsDir = filepath.Join(m.dir, "models")
	}
	if err := os.MkdirAll(s.ModelsDir, 0755); err != nil {
		return err
	}
	m.settings = s
	m.scan()
	if err := m.persist(); err != nil {
		m.settings = old
		return err
	}
	m.runtime = m.findRuntime()
	if m.runtime != "" {
		m.runtimeStatus = "Ready"
	} else {
		m.runtimeStatus = "Not installed"
	}
	m.notify()
	return nil
}
func (m *Manager) persist() error {
	b, err := json.MarshalIndent(m.settings, "", "  ")
	if err != nil {
		return err
	}
	if err = atomicWrite(filepath.Join(m.dir, "settings.json"), b); err != nil {
		return err
	}
	return nil
}
func (m *Manager) saveModels() error {
	b, err := json.MarshalIndent(m.models, "", "  ")
	if err != nil {
		return err
	}
	return atomicWrite(filepath.Join(m.dir, "models.json"), b)
}
func atomicWrite(path string, b []byte) error {
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, b, 0644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}
func (m *Manager) scan() {
	known := map[string]bool{}
	for i := range m.models {
		known[m.models[i].ID] = true
		if m.models[i].Path != "" {
			if _, err := os.Stat(m.models[i].Path); err != nil {
				m.models[i].Path = ""
			}
		}
	}
	for _, v := range Catalog {
		if !known[v.ID] {
			m.models = append(m.models, v)
			known[v.ID] = true
		}
	}
	_ = filepath.WalkDir(m.settings.ModelsDir, func(p string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() || !strings.EqualFold(filepath.Ext(p), ".gguf") {
			return nil
		}
		for i := range m.models {
			if strings.EqualFold(m.models[i].Path, p) {
				return nil
			}
		}
		info, _ := d.Info()
		var size int64
		if info != nil {
			size = info.Size()
		}
		id := "local:" + d.Name()
		if !known[id] {
			m.models = append(m.models, Model{ID: id, Name: d.Name(), Description: "Local GGUF model", Path: p, Size: size})
			known[id] = true
		}
		return nil
	})
	sortModels(m.models, m.active, m.downloading)
}

func modelRank(m Model, active, downloading string) int {
	if active != "" && m.ID == active {
		return 0
	}
	if m.Path != "" {
		return 1
	}
	if downloading != "" && m.ID == downloading {
		return 2
	}
	return 3
}

func sortModels(models []Model, active, downloading string) {
	sort.SliceStable(models, func(i, j int) bool {
		ri, rj := modelRank(models[i], active, downloading), modelRank(models[j], active, downloading)
		if ri != rj {
			return ri < rj
		}
		ni, nj := strings.ToLower(models[i].Name), strings.ToLower(models[j].Name)
		if ni != nj {
			return ni < nj
		}
		return models[i].ID < models[j].ID
	})
}
func (m *Manager) findRuntime() string {
	if NormalizeRuntime(m.settings.Runtime) == "custom" {
		return resolveExecutable(m.settings.Executable)
	}
	if p := resolveExecutable(m.settings.Executable); p != "" {
		return p
	}
	for _, n := range []string{"llama-server.exe", "llama-server"} {
		if p := filepath.Join(m.dir, "runtime", n); fileExists(p) {
			return p
		}
	}
	for _, n := range []string{"llama-server.exe", "llama-server", "llama.exe", "llama"} {
		if p, err := exec.LookPath(n); err == nil {
			if strings.Contains(filepath.Base(p), "llama-server") {
				return p
			}
			if out, err := exec.Command(p, "--help").Output(); err == nil && bytes.Contains(out, []byte("serve")) {
				return p
			}
		}
	}
	return ""
}

// resolveExecutable returns the llama-server binary at path, whether path is the
// binary itself or a directory containing it.
func resolveExecutable(path string) string {
	if path == "" {
		return ""
	}
	if fi, err := os.Stat(path); err == nil && !fi.IsDir() {
		if strings.EqualFold(filepath.Base(path), "llama-server.exe") || strings.EqualFold(filepath.Base(path), "llama-server") {
			return path
		}
	}
	for _, n := range []string{"llama-server.exe", "llama-server", "build/bin/llama-server.exe", "build/bin/llama-server"} {
		p := filepath.Join(path, n)
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	return ""
}
func fileExists(path string) bool      { _, err := os.Stat(path); return err == nil }
func (m *Manager) RuntimePath() string { m.mu.Lock(); defer m.mu.Unlock(); return m.findRuntime() }
func (m *Manager) ModelDir() string    { m.mu.Lock(); defer m.mu.Unlock(); return m.settings.ModelsDir }
func (m *Manager) AddURL(raw string) error {
	raw = strings.TrimSpace(raw)
	if !strings.Contains(raw, "://") && strings.Contains(raw, ":") {
		parts := strings.SplitN(raw, ":", 2)
		if strings.Count(parts[0], "/") == 1 && strings.HasSuffix(strings.ToLower(parts[1]), ".gguf") {
			raw = "https://huggingface.co/" + parts[0] + "/resolve/main/" + url.PathEscape(parts[1])
		}
	}
	u, err := url.Parse(raw)
	if err != nil || u.Scheme != "https" || u.Host == "" || u.User != nil {
		return errors.New("enter an HTTPS URL to a GGUF file")
	}
	if u.Hostname() == "huggingface.co" && strings.Contains(u.Path, "/blob/") {
		u.Path = strings.Replace(u.Path, "/blob/", "/resolve/", 1)
	}
	name := filepath.Base(u.Path)
	if !strings.EqualFold(filepath.Ext(name), ".gguf") {
		return errors.New("the URL must point to a .gguf file")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	id := u.String()
	for _, v := range m.models {
		if v.ID == id || v.URL == id || strings.TrimSuffix(v.URL, "?download=true") == strings.TrimSuffix(id, "?download=true") {
			return nil
		}
	}
	m.models = append(m.models, Model{ID: id, Name: name, Description: "Custom model · HTTPS", URL: id})
	err = m.saveModels()
	m.notify()
	return err
}
func (m *Manager) Import(path string) error {
	if !strings.EqualFold(filepath.Ext(path), ".gguf") {
		return errors.New("select a .gguf model")
	}
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	b := make([]byte, 4)
	if _, err = io.ReadFull(f, b); err != nil || string(b) != "GGUF" {
		return errors.New("this is not a valid GGUF model")
	}
	st, err := f.Stat()
	if err != nil {
		return err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	for _, v := range m.models {
		if v.Path == path {
			return nil
		}
	}
	m.models = append(m.models, Model{ID: "local:" + path, Name: filepath.Base(path), Description: "Imported local model", Path: path, Size: st.Size()})
	err = m.saveModels()
	m.notify()
	return err
}
func (m *Manager) Remove(id string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	for i, v := range m.models {
		if v.ID == id {
			if v.Path == "" {
				if strings.HasPrefix(id, "https://") {
					m.models = append(m.models[:i], m.models[i+1:]...)
					err := m.saveModels()
					m.notify()
					return err
				}
				return nil
			}
			if m.active == id {
				return errors.New("stop the model before removing it")
			}
			if strings.HasPrefix(id, "local:") {
				m.models = append(m.models[:i], m.models[i+1:]...)
			} else {
				if strings.HasPrefix(v.Path, m.settings.ModelsDir+string(os.PathSeparator)) {
					if err := os.Remove(v.Path); err != nil && !os.IsNotExist(err) {
						return err
					}
				}
				m.models[i].Path = ""
				m.models[i].Size = 0
			}
			err := m.saveModels()
			m.notify()
			return err
		}
	}
	return errors.New("model not found")
}

func (m *Manager) EnsureRuntime() {
	m.mu.Lock()
	if m.runtimeBusy {
		m.mu.Unlock()
		return
	}
	if p := m.findRuntime(); p != "" {
		m.runtime = p
		m.runtimeStatus = "Ready"
		m.notify()
		m.mu.Unlock()
		return
	}
	m.runtimeBusy = true
	m.runtimeStatus = "Finding a compatible llama.cpp release…"
	m.lastError = ""
	m.notify()
	m.mu.Unlock()
	go func() {
		err := m.installRuntime()
		m.mu.Lock()
		m.runtimeBusy = false
		if err != nil {
			m.runtimeStatus = "Not installed"
			m.lastError = err.Error()
		} else {
			m.runtime = m.findRuntime()
			m.runtimeStatus = "Ready"
		}
		m.notify()
		m.mu.Unlock()
	}()
}
func (m *Manager) installRuntime() error {
	if NormalizeRuntime(m.settings.Runtime) == "custom" {
		return errors.New("custom llama.cpp build selected; set the llama-server.exe path in Settings")
	}
	arch := runtime.GOARCH
	if arch != "amd64" && arch != "arm64" {
		return fmt.Errorf("unsupported architecture: %s", arch)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	req, _ := http.NewRequestWithContext(ctx, "GET", "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest", nil)
	req.Header.Set("Accept", "application/vnd.github+json")
	req.Header.Set("User-Agent", "llama-tray/1.0")
	resp, err := m.client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return fmt.Errorf("GitHub: %s", resp.Status)
	}
	var rel struct {
		Body   string `json:"body"`
		Assets []struct {
			Name   string `json:"name"`
			URL    string `json:"browser_download_url"`
			Digest string `json:"digest"`
		} `json:"assets"`
	}
	if err = json.NewDecoder(resp.Body).Decode(&rel); err != nil {
		return err
	}
	if len(rel.Assets) == 0 || (len(rel.Assets) == 1 && rel.Assets[0].Name == "nightly-tag.txt") {
		match := regexp.MustCompile(`releases/tag/(b[0-9]+)`).FindStringSubmatch(rel.Body)
		if len(match) > 1 {
			req, _ = http.NewRequestWithContext(ctx, "GET", "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/"+match[1], nil)
			req.Header.Set("User-Agent", "llama-tray/1.0")
			resp2, e := m.client.Do(req)
			if e != nil {
				return e
			}
			defer resp2.Body.Close()
			if resp2.StatusCode != 200 {
				return fmt.Errorf("GitHub: %s", resp2.Status)
			}
			if e = json.NewDecoder(resp2.Body).Decode(&rel); e != nil {
				return e
			}
		}
	}
	var target string
	if arch == "arm64" {
		for _, a := range rel.Assets {
			n := strings.ToLower(a.Name)
			if strings.HasPrefix(n, "llama-") && strings.Contains(n, "win-cpu-arm64") && strings.HasSuffix(n, ".zip") {
				target = a.URL
				break
			}
		}
	} else {
		for _, a := range rel.Assets {
			n := strings.ToLower(a.Name)
			if strings.HasPrefix(n, "llama-") && strings.Contains(n, "win-cpu-x64") && strings.HasSuffix(n, ".zip") {
				target = a.URL
				break
			}
		}
	}
	if target == "" {
		return fmt.Errorf("no compatible Windows %s llama.cpp release asset found; set a local llama-server.exe in Settings", arch)
	}
	m.mu.Lock()
	dir := filepath.Join(m.dir, "runtime")
	m.runtimeStatus = "Downloading llama.cpp…"
	m.notify()
	m.mu.Unlock()
	if err = os.MkdirAll(dir, 0755); err != nil {
		return err
	}
	z := filepath.Join(dir, "download.zip")
	if err = download(context.Background(), m.client, target, z, nil); err != nil {
		return err
	}
	defer os.Remove(z)
	r, err := zip.OpenReader(z)
	if err != nil {
		return err
	}
	defer r.Close()
	for _, f := range r.File {
		if f.FileInfo().IsDir() {
			continue
		}
		n := filepath.Base(f.Name)
		if strings.Contains(n, "\\") {
			n = filepath.Base(strings.ReplaceAll(n, "\\", "/"))
		}
		if n == "." || n == "" || strings.Contains(n, ":") {
			continue
		}
		if strings.HasSuffix(strings.ToLower(n), ".exe") {
			if n != "llama-server.exe" && n != "llama.exe" && n != "llama-server" && n != "llama" {
				continue
			}
		} else if !strings.HasSuffix(strings.ToLower(n), ".dll") && !strings.HasSuffix(strings.ToLower(n), ".so") && !strings.HasSuffix(strings.ToLower(n), ".dylib") {
			continue
		}
		rc, err := f.Open()
		if err != nil {
			return err
		}
		b, err := io.ReadAll(rc)
		rc.Close()
		if err != nil {
			return err
		}
		if err = os.WriteFile(filepath.Join(dir, n), b, 0755); err != nil {
			return err
		}
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.findRuntime() == "" {
		return errors.New("release did not contain llama-server.exe")
	}
	return nil
}

func (m *Manager) Download(id string) {
	m.mu.Lock()
	if m.downloading != "" {
		m.mu.Unlock()
		return
	}
	var model *Model
	for i := range m.models {
		if m.models[i].ID == id {
			model = &m.models[i]
			break
		}
	}
	if model == nil || model.URL == "" || model.Path != "" {
		m.mu.Unlock()
		return
	}
	cp := *model
	ctx, cancel := context.WithCancel(context.Background())
	m.downloadCancel = cancel
	m.downloading = id
	m.downloaded = 0
	m.total = 0
	m.downloadError = ""
	m.downloadGeneration++
	generation := m.downloadGeneration
	dir := m.settings.ModelsDir
	downloadURL := ResolveDownloadURL(cp.URL, m.settings.DownloadSource)
	m.notify()
	m.mu.Unlock()
	go func() {
		defer cancel()
		if err := os.MkdirAll(dir, 0755); err != nil {
			m.downloadFinished(generation, id, "", err)
			return
		}
		name := filepath.Base(downloadURL)
		if u, err := url.Parse(downloadURL); err == nil {
			name = filepath.Base(u.Path)
		}
		if name == "" || name == "." {
			name = "model.gguf"
		}
		if !strings.EqualFold(filepath.Ext(name), ".gguf") {
			name += ".gguf"
		}
		target := filepath.Join(dir, name)
		err := download(ctx, m.client, downloadURL, target, func(done, total int64) {
			m.mu.Lock()
			if m.downloadGeneration == generation {
				m.downloaded = done
				m.total = total
				m.notify()
			}
			m.mu.Unlock()
		})
		if err == nil {
			f, e := os.Open(target)
			if e == nil {
				b := make([]byte, 4)
				_, e = io.ReadFull(f, b)
				f.Close()
				if e == nil && string(b) != "GGUF" {
					e = errors.New("download is not a GGUF file")
				}
			}
			err = e
			if err != nil {
				_ = os.Remove(target)
				_ = os.Remove(target + ".part")
			}
		}
		m.downloadFinished(generation, id, target, err)
	}()
}
func (m *Manager) downloadFinished(g int, id, path string, err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.downloadGeneration != g {
		return
	}
	if err != nil {
		if errors.Is(err, context.Canceled) {
			m.downloadError = "Canceled; resume anytime"
		} else {
			m.downloadError = err.Error()
		}
	} else {
		for i := range m.models {
			if m.models[i].ID == id {
				m.models[i].Path = path
				if s, e := os.Stat(path); e == nil {
					m.models[i].Size = s.Size()
				}
				break
			}
		}
		_ = m.saveModels()
	}
	m.downloading = ""
	m.downloadCancel = nil
	m.notify()
}
func (m *Manager) CancelDownload() {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.downloadCancel != nil {
		m.downloadCancel()
	}
}
func download(ctx context.Context, client *http.Client, raw, target string, progress func(int64, int64)) error {
	part := target + ".part"
	var start int64
	if st, err := os.Stat(part); err == nil {
		start = st.Size()
	}
	req, err := http.NewRequestWithContext(ctx, "GET", raw, nil)
	if err != nil {
		return err
	}
	req.Header.Set("User-Agent", "llama-tray/1.0")
	if start > 0 {
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", start))
	}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode == 416 {
		if e := os.Remove(part); e != nil {
			return e
		}
		return download(ctx, client, raw, target, progress)
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return fmt.Errorf("download: %s", resp.Status)
	}
	if resp.StatusCode == 200 {
		start = 0
	}
	if start > 0 && resp.StatusCode == 206 && resp.Header.Get("Content-Range") != "" {
		if _, end, ok := strings.Cut(resp.Header.Get("Content-Range"), " "); ok {
			if first, _, ok := strings.Cut(end, "-"); ok {
				if got, e := strconv.ParseInt(first, 10, 64); e != nil || got != start {
					return errors.New("server returned an invalid download range")
				}
			}
		}
	}
	flags := os.O_CREATE | os.O_WRONLY
	if start > 0 {
		flags |= os.O_APPEND
	} else {
		flags |= os.O_TRUNC
	}
	f, err := os.OpenFile(part, flags, 0644)
	if err != nil {
		return err
	}
	total := resp.ContentLength
	if total >= 0 {
		total += start
	}
	if progress != nil {
		progress(start, total)
	}
	buf := make([]byte, 64*1024)
	last := time.Now()
	for {
		n, e := resp.Body.Read(buf)
		if n > 0 {
			if _, we := f.Write(buf[:n]); we != nil {
				f.Close()
				return we
			}
			start += int64(n)
			if progress != nil && time.Since(last) > 100*time.Millisecond {
				progress(start, total)
				last = time.Now()
			}
		}
		if e != nil {
			if e != io.EOF {
				f.Close()
				return e
			}
			break
		}
	}
	if progress != nil {
		progress(start, total)
	}
	if err = f.Close(); err != nil {
		return err
	}
	if total > 0 && start != total {
		return errors.New("download incomplete")
	}
	return os.Rename(part, target)
}

func (m *Manager) Start(id string) {
	m.mu.Lock()
	if m.process != nil || m.active != "" {
		m.mu.Unlock()
		return
	}
	if !m.checkPort(m.settings.Host, m.settings.Port) {
		m.lastError = fmt.Sprintf("port %d is already in use on %s; choose another in Settings", m.settings.Port, normalizeHost(m.settings.Host))
		m.notify()
		m.mu.Unlock()
		return
	}
	var model *Model
	for i := range m.models {
		if m.models[i].ID == id {
			model = &m.models[i]
			break
		}
	}
	if model == nil || model.Path == "" {
		m.mu.Unlock()
		return
	}
	cp := *model
	p := m.findRuntime()
	if p == "" {
		m.lastError = "llama.cpp is not installed; install it or select llama-server.exe in Settings"
		m.notify()
		m.mu.Unlock()
		return
	}
	webuiDir := filepath.Join(m.dir, "webui")
	if !fileExists(filepath.Join(webuiDir, "index.html")) {
		webuiDir = filepath.Join(filepath.Dir(p), "webui")
	}
	args := launchArgs(p, webuiDir, cp, m.settings)
	ctx, cancel := context.WithCancel(context.Background())
	cmd := exec.CommandContext(ctx, p, args...)
	cmd.Dir = filepath.Dir(p)
	if logFile, err := os.OpenFile(filepath.Join(m.dir, "llama-server.log"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0644); err == nil {
		cmd.Stdout = logFile
		cmd.Stderr = logFile
	}
	configureProcess(cmd)
	if err := cmd.Start(); err != nil {
		if f, ok := cmd.Stdout.(*os.File); ok {
			f.Close()
		}
		cancel()
		m.lastError = err.Error()
		m.notify()
		m.mu.Unlock()
		return
	}
	m.process = cmd
	m.processStop = cancel
	m.processDone = make(chan struct{})
	m.active = id
	m.serverStatus = "Loading model…"
	m.webUIAvailable = false
	m.lastError = ""
	m.generation++
	g := m.generation
	host := m.settings.Host
	port := m.settings.Port
	done := m.processDone
	m.notify()
	m.mu.Unlock()
	go func() {
		err := cmd.Wait()
		if f, ok := cmd.Stdout.(*os.File); ok {
			f.Close()
		}
		m.mu.Lock()
		if m.generation == g {
			m.process = nil
			m.processStop = nil
			m.active = ""
			m.serverStatus = "Stopped"
			m.webUIAvailable = false
			if err != nil && !m.suppress {
				m.lastError = fmt.Sprintf("llama.cpp exited: %v", err)
			}
			m.suppress = false
			close(done)
			m.notify()
		}
		m.mu.Unlock()
	}()
	go func() {
		for {
			select {
			case <-done:
				return
			case <-time.After(350 * time.Millisecond):
			}
			if health(host, port) {
				hasUI := probeWebUI(host, port)
				m.mu.Lock()
				if m.generation == g && m.process != nil {
					m.serverStatus = "Ready"
					m.webUIAvailable = hasUI
					m.notify()
				}
				m.mu.Unlock()
				return
			}
		}
	}()
}
func (m *Manager) Stop() {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.process != nil {
		m.suppress = true
		m.processStop()
		m.serverStatus = "Stopping…"
		m.notify()
	}
}
func (m *Manager) Close() {
	m.mu.Lock()
	if m.downloadCancel != nil {
		m.downloadCancel()
	}
	var done chan struct{}
	if m.process != nil {
		m.suppress = true
		m.processStop()
		done = m.processDone
	}
	m.mu.Unlock()
	if done != nil {
		select {
		case <-done:
		case <-time.After(3 * time.Second):
		}
	}
}
func health(host string, port int) bool {
	c := http.Client{Timeout: 700 * time.Millisecond}
	resp, err := c.Get(fmt.Sprintf("http://%s/health", net.JoinHostPort(ClientHost(host), strconv.Itoa(port))))
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	return resp.StatusCode == 200
}
func probeWebUI(host string, port int) bool {
	c := http.Client{Timeout: 700 * time.Millisecond}
	resp, err := c.Get(fmt.Sprintf("http://%s/", net.JoinHostPort(ClientHost(host), strconv.Itoa(port))))
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	return resp.StatusCode == 200 && strings.Contains(strings.ToLower(resp.Header.Get("Content-Type")), "text/html")
}
func (m *Manager) Host() string {
	m.mu.Lock()
	defer m.mu.Unlock()
	return normalizeHost(m.settings.Host)
}
func (m *Manager) Port() int { m.mu.Lock(); defer m.mu.Unlock(); return m.settings.Port }
func (m *Manager) Chat(ctx context.Context, messages []Message, token func(string)) error {
	m.mu.Lock()
	host := m.settings.Host
	port := m.settings.Port
	active := m.active
	m.mu.Unlock()
	if active == "" {
		return errors.New("start a model first")
	}
	b, _ := json.Marshal(map[string]any{"messages": messages, "stream": true, "cache_prompt": true})
	req, err := http.NewRequestWithContext(ctx, "POST", fmt.Sprintf("http://%s/v1/chat/completions", net.JoinHostPort(ClientHost(host), strconv.Itoa(port))), bytes.NewReader(b))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	client := &http.Client{}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return fmt.Errorf("llama.cpp: %s: %s", resp.Status, strings.TrimSpace(string(b)))
	}
	scan := bufio.NewScanner(resp.Body)
	scan.Buffer(make([]byte, 4096), 1024*1024)
	for scan.Scan() {
		line := scan.Text()
		if line == "data: [DONE]" {
			break
		}
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		var v struct {
			Choices []struct {
				Delta struct {
					Content string `json:"content"`
				} `json:"delta"`
			} `json:"choices"`
			Error struct {
				Message string `json:"message"`
			} `json:"error"`
		}
		if json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &v) != nil {
			continue
		}
		if v.Error.Message != "" {
			return errors.New(v.Error.Message)
		}
		if len(v.Choices) > 0 && v.Choices[0].Delta.Content != "" {
			token(v.Choices[0].Delta.Content)
		}
	}
	return scan.Err()
}
func (m *Manager) CheckPort(port int) bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.checkPort(m.settings.Host, port)
}
func (m *Manager) checkPort(host string, port int) bool {
	l, err := net.Listen("tcp", net.JoinHostPort(normalizeHost(host), strconv.Itoa(port)))
	if err != nil {
		return false
	}
	l.Close()
	return true
}
