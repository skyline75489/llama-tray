package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
	"llama-tray/internal/engine"
)

func TestViews(t *testing.T) {
	dir := t.TempDir()
	local := filepath.Join(dir, "models", "Zeta-7B-Q4_K_M.gguf")
	if err := os.MkdirAll(filepath.Dir(local), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(local, []byte("GGUF"), 0644); err != nil {
		t.Fatal(err)
	}

	a := newApp(engine.New(dir))
	tt := ui.NewTester(a.view, 460, 640)
	defer tt.Close()

	texts := tt.Texts()
	if !tt.HasText("Llama Tray") || !tt.HasText("Zeta-7B-Q4_K_M") || !tt.HasText("Browse more") || !tt.HasText("Qwen3.5 4B") {
		t.Fatalf("texts: %q", texts)
	}
	idxInstalled, idxBrowse, idxCatalog := -1, -1, -1
	for i, txt := range texts {
		if txt == "Zeta-7B-Q4_K_M" && idxInstalled == -1 {
			idxInstalled = i
		}
		if txt == "Browse more" && idxBrowse == -1 {
			idxBrowse = i
		}
		if txt == "Qwen3.5 4B" && idxCatalog == -1 {
			idxCatalog = i
		}
	}
	if idxInstalled < 0 || idxBrowse < 0 || idxCatalog < 0 || !(idxInstalled < idxBrowse && idxBrowse < idxCatalog) {
		t.Fatalf("expected installed model (%d) before Browse more (%d) and catalog (%d): %q", idxInstalled, idxBrowse, idxCatalog, texts)
	}

	// Open in-place details view and return
	if err := tt.Click("Zeta-7B-Q4_K_M"); err != nil {
		t.Fatal(err)
	}
	if !tt.HasText("Start model") || !tt.HasText("Copy model ID") {
		t.Fatalf("detail texts: %q", tt.Texts())
	}
	if err := tt.Click("Back to models"); err != nil {
		t.Fatal(err)
	}
	if !tt.HasText("Browse more") {
		t.Fatalf("list texts after back: %q", tt.Texts())
	}

	// Settings tab (verify no hardcoded model-specific text and no Chat tab)
	if tt.HasText("Chat") {
		t.Fatalf("unexpected Chat tab in texts: %q", tt.Texts())
	}
	if err := tt.Click("Settings"); err != nil {
		t.Fatal(err)
	}
	if !tt.HasText("Runtime and storage") || !tt.HasText("Server and performance") {
		t.Fatalf("settings texts: %q", tt.Texts())
	}
	for _, txt := range tt.Texts() {
		if strings.Contains(strings.ToLower(txt), "spark") {
			t.Fatalf("unexpected hardcoded model text in settings: %q", txt)
		}
	}

	if u := tt.Untracked(); len(u) > 0 {
		t.Fatalf("untracked: %v", u)
	}
}
