package engine

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

func TestSettingsAndImport(t *testing.T) {
	dir := t.TempDir()
	m := New(dir)
	if got := m.Snapshot(); len(got.Models) != len(Catalog) || got.Settings.Port != 8080 {
		t.Fatalf("%+v", got)
	}
	s := m.Snapshot().Settings
	s.Port = 9000
	s.GPU = 0
	if err := m.Save(s); err != nil {
		t.Fatal(err)
	}
	if got := New(dir).Snapshot().Settings; got.Port != 9000 || got.GPU != 0 {
		t.Fatalf("%+v", got)
	}
	s.Port = 1
	if err := m.Save(s); err == nil {
		t.Fatal("invalid port accepted")
	}
	path := filepath.Join(dir, "sample.gguf")
	if err := os.WriteFile(path, []byte("GGUF test"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := m.Import(path); err != nil {
		t.Fatal(err)
	}
	got := m.Snapshot()
	if len(got.Models) != len(Catalog)+1 {
		t.Fatalf("%+v", got.Models)
	}
	if got.Models[0].Path != path {
		t.Fatalf("expected installed model first, got %+v", got.Models[0])
	}
	if err := m.Remove("local:" + path); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(path); err != nil {
		t.Fatal("imported file was deleted", err)
	}
}
func TestRuntimeSelection(t *testing.T) {
	dir := t.TempDir()
	m := New(dir)
	exe := filepath.Join(dir, "llama-server.exe")
	if err := os.WriteFile(exe, []byte("fake"), 0o755); err != nil {
		t.Fatal(err)
	}
	s := m.Snapshot().Settings
	s.Runtime = "custom"
	s.Executable = exe
	if err := m.Save(s); err != nil {
		t.Fatal(err)
	}
	if got := New(dir).RuntimePath(); got != exe {
		t.Fatalf("custom runtime = %q, want %q", got, exe)
	}
	// Unknown runtime normalizes to auto.
	s.Runtime = "bogus"
	if err := m.Save(s); err != nil {
		t.Fatal(err)
	}
	if got := New(dir).Snapshot().Settings.Runtime; got != "auto" {
		t.Fatalf("runtime = %q, want auto", got)
	}
	// Custom with a missing explicit path resolves to nothing (no silent fallback).
	s.Runtime = "custom"
	s.Executable = filepath.Join(dir, "missing")
	if err := m.Save(s); err != nil {
		t.Fatal(err)
	}
	if got := New(dir).RuntimePath(); got != "" {
		t.Fatalf("custom runtime = %q, want empty", got)
	}
	// Auto with an explicit path still uses it.
	s.Runtime = "auto"
	s.Executable = exe
	if err := m.Save(s); err != nil {
		t.Fatal(err)
	}
	if got := New(dir).RuntimePath(); got != exe {
		t.Fatalf("auto+executable runtime = %q, want %q", got, exe)
	}
}

func TestAddURL(t *testing.T) {
	m := New(t.TempDir())
	if err := m.AddURL("Qwen/Qwen3-0.6B-GGUF:Qwen3-0.6B-Q8_0.gguf"); err != nil {
		t.Fatal(err)
	}
	if err := m.AddURL("https://example.com/model.gguf"); err != nil {
		t.Fatal(err)
	}
	if err := m.AddURL("http://example.com/model.gguf"); err == nil {
		t.Fatal("HTTP accepted")
	}
	if err := m.AddURL("https://example.com/model.exe"); err == nil {
		t.Fatal("EXE accepted")
	}
}
func TestDownloadResume(t *testing.T) {
	data := "GGUF data for a resumable download"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if got := r.Header.Get("Range"); got != "" {
			if got != "bytes=4-" {
				t.Errorf("range %q", got)
			}
			w.Header().Set("Content-Range", fmt.Sprintf("bytes 4-%d/%d", len(data)-1, len(data)))
			w.Header().Set("Content-Length", strconv.Itoa(len(data)-4))
			w.WriteHeader(206)
			fmt.Fprint(w, data[4:])
			return
		}
		fmt.Fprint(w, data)
	}))
	defer srv.Close()
	path := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(path+".part", []byte(data[:4]), 0644); err != nil {
		t.Fatal(err)
	}
	if err := download(context.Background(), srv.Client(), srv.URL, path, nil); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(path)
	if err != nil || string(b) != data {
		t.Fatalf("%q %v", b, err)
	}
}
func TestChatStream(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" || r.Method != "POST" {
			t.Errorf("%s %s", r.Method, r.URL.Path)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"!\"}}]}\n\ndata: [DONE]\n\n")
	}))
	defer srv.Close()
	m := New(t.TempDir())
	port, _ := strconv.Atoi(strings.Split(srv.URL, ":")[2])
	m.settings.Port = port
	m.active = "test"
	var got string
	if err := m.Chat(context.Background(), []Message{{Role: "user", Content: "Hi"}}, func(s string) { got += s }); err != nil || got != "Hello!" {
		t.Fatalf("%q %v", got, err)
	}
}

func TestProbeWebUI(t *testing.T) {
	htmlSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		fmt.Fprint(w, "<!doctype html><html></html>")
	}))
	defer htmlSrv.Close()
	p1, _ := strconv.Atoi(strings.Split(htmlSrv.URL, ":")[2])
	if !probeWebUI("127.0.0.1", p1) {
		t.Fatal("expected WebUI to be detected as available")
	}

	notFoundSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusNotFound)
		fmt.Fprint(w, `{"error":"not found"}`)
	}))
	defer notFoundSrv.Close()
	p2, _ := strconv.Atoi(strings.Split(notFoundSrv.URL, ":")[2])
	if probeWebUI("127.0.0.1", p2) {
		t.Fatal("expected 404 server to report WebUI unavailable")
	}
}

func TestDownloadSourceAndCatalog(t *testing.T) {
	hf := "https://huggingface.co/OpenBMB/MiniCPM5-15B-A2.5B-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Q4_K_M.gguf?download=true"
	if got := ResolveDownloadURL(hf, "huggingface"); got != hf {
		t.Fatalf("hf url changed: %q", got)
	}
	wantMS := "https://modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-GGUF/resolve/master/MiniCPM5-15B-A2.5B-Q4_K_M.gguf"
	if got := ResolveDownloadURL(hf, "modelscope"); got != wantMS {
		t.Fatalf("modelscope url = %q, want %q", got, wantMS)
	}
	custom := "https://example.com/custom.gguf"
	if got := ResolveDownloadURL(custom, "modelscope"); got != custom {
		t.Fatalf("custom url changed: %q", got)
	}

	m := New(t.TempDir())
	s := m.Snapshot().Settings
	s.DownloadSource = "invalid"
	if err := m.Save(s); err == nil {
		t.Fatal("invalid download source accepted")
	}
	s.DownloadSource = "modelscope"
	if err := m.Save(s); err != nil {
		t.Fatal(err)
	}
	if got := New(m.dir).Snapshot().Settings.DownloadSource; got != "modelscope" {
		t.Fatalf("DownloadSource = %q, want modelscope", got)
	}
	found := false
	for _, item := range m.Snapshot().Models {
		if item.ID == "OpenBMB/MiniCPM5-15B-A2.5B-GGUF:Q4_K_M" {
			found = true
		}
	}
	if !found {
		t.Fatal("MiniCPM5 15B A2.5B missing from catalog")
	}
}
