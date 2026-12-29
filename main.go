package main

import (
	"bytes"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"log"
	"net"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"
	"unicode"

	"github.com/egoist/mygo"
	s "github.com/egoist/mygo/style"
	"github.com/egoist/mygo/ui"
	"llama-tray/internal/engine"
)

type app struct {
	manager                                                            *engine.Manager
	win                                                                *mygo.Window
	tray                                                               *mygo.Tray
	tab                                                                *ui.Signal[int]
	snapshot                                                           *ui.Signal[engine.Snapshot]
	detailID                                                           *ui.Signal[string]
	search                                                             *ui.Signal[string]
	status                                                             *ui.Signal[string]
	notice                                                             *ui.Signal[string]
	settings                                                           engine.Settings
	downloadSource                                                     *ui.Signal[string]
	runtime                                                            *ui.Signal[string]
	host, port, ctx, threads, gpu, parallel, cacheType, flashAttention *ui.Signal[string]
	executable, modelsDir                                              *ui.Signal[string]
	startup                                                            *ui.Signal[bool]
}

var (
	sourceOptions  = []string{"huggingface", "modelscope"}
	runtimeOptions = []string{"auto", "custom"}
	cacheOptions   = []string{"auto", "f16", "q8_0", "q4_0", "bf16", "f32", "q5_1", "q5_0", "q4_1", "iq4_nl"}
	flashOptions   = []string{"auto", "on", "off"}
	paramRe        = regexp.MustCompile(`(?i)\b(\d+(?:\.\d+)?[BM])\b`)
	quantRe        = regexp.MustCompile(`(?i)\b((?:IQ|Q)\d(?:_[A-Z0-9]+)+|Q\d_0|Q\d_1|BF16|F16|F32|MXFP4)\b`)
)

func newApp(m *engine.Manager) *app {
	st := m.Snapshot()
	cache := strings.ToLower(strings.TrimSpace(st.Settings.CacheType))
	if cache == "" {
		cache = "auto"
	}
	flash := strings.ToLower(strings.TrimSpace(st.Settings.FlashAttention))
	if flash == "" {
		flash = "auto"
	}
	src := strings.ToLower(strings.TrimSpace(st.Settings.DownloadSource))
	if src != "modelscope" {
		src = "huggingface"
	}
	return &app{
		manager:        m,
		tab:            ui.NewSignal(0),
		snapshot:       ui.NewSignalFunc(st, nil),
		detailID:       ui.NewSignal(""),
		search:         ui.NewSignal(""),
		status:         ui.NewSignal(""),
		notice:         ui.NewSignal(""),
		settings:       st.Settings,
		downloadSource: ui.NewSignal(src),
		runtime:        ui.NewSignal(engine.NormalizeRuntime(st.Settings.Runtime)),
		host:           ui.NewSignal(st.Settings.Host),
		port:           ui.NewSignal(strconv.Itoa(st.Settings.Port)),
		ctx:            ui.NewSignal(strconv.Itoa(st.Settings.Context)),
		threads:        ui.NewSignal(strconv.Itoa(st.Settings.Threads)),
		gpu:            ui.NewSignal(strconv.Itoa(st.Settings.GPU)),
		parallel:       ui.NewSignal(strconv.Itoa(st.Settings.Parallel)),
		cacheType:      ui.NewSignal(cache),
		flashAttention: ui.NewSignal(flash),
		executable:     ui.NewSignal(st.Settings.Executable),
		modelsDir:      ui.NewSignal(st.Settings.ModelsDir),
		startup:        ui.NewSignal(st.Settings.Startup),
	}
}

var (
	colorGreen = s.RGB(63, 185, 80)
	colorAmber = s.RGB(210, 153, 34)
	colorRed   = s.RGB(248, 81, 73)

	pageStyle = s.Of(
		s.Width(s.Fill), s.Height(s.Fill),
		s.Background(s.Palette.Background),
		s.Padding(14, 16, 12, 16), s.Gap(10),
	)
	surfaceCard = s.Of(
		s.Background(s.Palette.Surface),
		s.Radius(10),
		s.BorderWidth(1), s.BorderColor(s.Palette.Border),
		s.Padding(10), s.Gap(8),
	)
	rowStyle     = s.Of(s.Direction(s.Horizontal), s.Align(s.Center), s.Gap(8))
	fieldStyle   = s.Of(s.Grow(1), s.MinWidth(0))
	mutedStyle   = s.Of(s.FontSize(12), s.TextColor(s.Palette.TextMuted))
	captionStyle = s.Of(s.FontSize(11), s.TextColor(s.Palette.TextMuted))
	sectionTitle = s.Of(s.FontSize(12), s.FontWeight(s.Semibold), s.TextColor(s.Palette.TextMuted))
	chipStyle    = s.Of(
		s.Background(s.Palette.Background),
		s.BorderWidth(1), s.BorderColor(s.Palette.Border),
		s.Radius(5), s.Padding(1, 5),
	)
	chipTextStyle = s.Of(s.FontSize(10), s.FontWeight(s.Medium), s.TextColor(s.Palette.TextMuted), s.SingleLine(true))
	ghostBtnStyle = s.Of(
		s.Padding(4, 8), s.Radius(6),
		s.Background(s.Color{}),
		s.Hover(s.Background(s.Palette.SurfaceHover)),
		s.Pressed(s.Background(s.Palette.SurfacePressed)),
	)
	actionRowStyle = s.Of(
		s.Width(s.Fill), s.Direction(s.Horizontal), s.Align(s.Center), s.Gap(8),
		s.Padding(8, 10), s.Radius(7),
		s.Hover(s.Background(s.Palette.SurfaceHover)),
		s.Pressed(s.Background(s.Palette.SurfacePressed)),
	)
	modelRowStyle = s.Of(
		s.Direction(s.Horizontal), s.Align(s.Center), s.Gap(8),
		s.Padding(7, 8), s.Radius(8),
		s.Hover(s.Background(s.Palette.SurfaceHover)),
	)
	monogramTile = s.Of(
		s.Width(32), s.Height(32), s.Radius(7),
		s.Background(s.Palette.Background),
		s.BorderWidth(1), s.BorderColor(s.Palette.Border),
		s.Align(s.Center), s.Justify(s.Center),
	)
)

func (a *app) flash(msg string) {
	a.notice.Set(msg)
	if a.win == nil {
		return
	}
	time.AfterFunc(2*time.Second, func() {
		if a.win != nil {
			a.win.Update(func() {
				if a.notice.Peek() == msg {
					a.notice.Set("")
				}
			})
		}
	})
}

func (a *app) modelByID(id string) (engine.Model, bool) {
	for _, m := range a.snapshot.Get().Models {
		if m.ID == id {
			return m, true
		}
	}
	return engine.Model{}, false
}

func (a *app) activeModelName() string {
	st := a.snapshot.Get()
	if st.Active == "" {
		return ""
	}
	for _, m := range st.Models {
		if m.ID == st.Active {
			return cleanModelName(m.Name)
		}
	}
	return st.Active
}

func cleanModelName(name string) string {
	n := strings.TrimSpace(name)
	if strings.HasSuffix(strings.ToLower(n), ".gguf") {
		n = n[:len(n)-5]
	}
	return n
}

func extractParams(m engine.Model) string {
	if hit := paramRe.FindStringSubmatch(m.Name + " " + m.ID); len(hit) > 1 {
		return strings.ToUpper(hit[1])
	}
	return ""
}

func extractQuant(m engine.Model) string {
	if hit := quantRe.FindStringSubmatch(m.Name + " " + m.ID + " " + m.Description); len(hit) > 1 {
		return strings.ToUpper(hit[1])
	}
	return ""
}

func formatSize(size int64) string {
	if size <= 0 {
		return ""
	}
	const gb = 1024 * 1024 * 1024
	const mb = 1024 * 1024
	if size >= gb {
		return fmt.Sprintf("%.1f GB", float64(size)/float64(gb))
	}
	return fmt.Sprintf("%.0f MB", float64(size)/float64(mb))
}

func modelInitial(name string) string {
	for _, r := range cleanModelName(name) {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			return strings.ToUpper(string(r))
		}
	}
	return "M"
}

func looksLikeURLOrSpec(q string) bool {
	q = strings.TrimSpace(q)
	if q == "" {
		return false
	}
	if strings.HasPrefix(strings.ToLower(q), "https://") {
		return true
	}
	if strings.Contains(q, "/") && strings.Contains(q, ":") && strings.HasSuffix(strings.ToLower(q), ".gguf") {
		return true
	}
	return false
}

func (a *app) view() {
	ui.Shortcut(0, ui.KeyEscape, func() {
		if a.tab.Peek() == 0 && a.detailID.Peek() != "" {
			a.detailID.Set("")
			return
		}
		a.hide()
	})
	ui.Shortcut(ui.Cmd, ui.KeyW, a.hide)

	ui.Column().Style(pageStyle).Children(func() {
		// 1. Compact Brand Header (drag handle)
		ui.Row().Style(rowStyle).DragWindow().Children(func() {
			ui.Box().Style(
				s.Width(26), s.Height(26), s.Radius(7),
				s.Background(s.Palette.Accent.Alpha(0.16)),
				s.BorderWidth(1), s.BorderColor(s.Palette.Accent.Alpha(0.3)),
				s.Align(s.Center), s.Justify(s.Center),
			).Children(func() {
				ui.Text("L").Style(s.FontSize(13), s.FontWeight(s.Bold), s.TextColor(s.Palette.Accent))
			})
			ui.Text("Llama Tray").Style(s.FontSize(15), s.FontWeight(s.Semibold))
			ui.Spacer()
			ui.ButtonBase().Style(
				s.Direction(s.Horizontal), s.Align(s.Center), s.Gap(6),
				s.Padding(3, 8), s.Radius(12),
				s.Background(s.Palette.Surface),
				s.BorderWidth(1), s.BorderColor(s.Palette.Border),
				s.Hover(s.Background(s.Palette.SurfaceHover)),
			).Hidden(func() bool { return a.snapshot.Get().Active == "" }).OnClick(a.openWebUI).Label("Open WebUI").Children(func() {
				ui.Box().Style(s.Width(7), s.Height(7), s.Radius(4), s.Background(func() s.Color {
					if a.snapshot.Get().ServerStatus == "Ready" {
						return colorGreen
					}
					return colorAmber
				}))
				ui.Text(func() string {
					name := a.activeModelName()
					if len(name) > 18 {
						return name[:18] + "…"
					}
					return name
				}).Style(s.FontSize(11), s.FontWeight(s.Medium), s.SingleLine(true))
			})
			ui.ButtonBase().Style(ghostBtnStyle, s.Width(28), s.Height(26), s.Align(s.Center), s.Justify(s.Center)).
				Label("Hide window").OnClick(a.hide).Children(func() {
				ui.Text("—").Style(s.FontSize(12), s.TextColor(s.Palette.TextMuted))
			})
		})

		// 2. Clean Segmented View Switcher
		ui.Segmented(a.tab, "Models", "Settings").FillEqually().Label("View")

		// 3. Active Panel
		ui.TabPanels(a.tab, a.modelsView, a.settingsView)

		// 4. Inline error / feedback banner (only when non-empty)
		ui.Row().Style(
			s.Direction(s.Horizontal), s.Align(s.Center), s.Gap(8),
			s.Padding(6, 10), s.Radius(7),
			s.Background(colorRed.Alpha(0.12)),
			s.BorderWidth(1), s.BorderColor(colorRed.Alpha(0.3)),
		).Hidden(func() bool { return a.status.Get() == "" }).Children(func() {
			ui.Text(a.status).Style(s.Grow(1), s.FontSize(11), s.TextColor(colorRed))
			ui.ButtonBase().Style(s.Padding(2, 6), s.Radius(4)).Label("Dismiss").OnClick(func() { a.status.Set("") }).Children(func() {
				ui.Text("×").Style(s.FontSize(12), s.TextColor(colorRed))
			})
		})

		// 5. Compact Status Footer (inspired by Llama-Windows)
		ui.Row().Style(rowStyle, s.Padding(2, 2, 0, 2)).Children(func() {
			ui.Box().Style(s.Width(8), s.Height(8), s.Radius(4), s.Background(func() s.Color {
				st := a.snapshot.Get()
				if st.Error != "" || st.DownloadError != "" {
					return colorRed
				}
				if st.Active != "" && st.ServerStatus == "Ready" {
					return colorGreen
				}
				if st.Active != "" || st.Downloading != "" || (st.RuntimeStatus != "Ready" && st.RuntimeStatus != "Not installed") {
					return colorAmber
				}
				if st.RuntimeStatus == "Ready" {
					return colorGreen
				}
				return s.Palette.TextMuted
			}))
			ui.Text(func() string {
				if n := a.notice.Get(); n != "" {
					return n
				}
				st := a.snapshot.Get()
				if st.Error != "" {
					return st.Error
				}
				if st.DownloadError != "" {
					return st.DownloadError
				}
				if st.Downloading != "" {
					if st.Total > 0 {
						pct := int(float64(st.Downloaded) * 100 / float64(st.Total))
						return fmt.Sprintf("Downloading · %d%% (%s / %s)", pct, formatSize(st.Downloaded), formatSize(st.Total))
					}
					return fmt.Sprintf("Downloading · %s", formatSize(st.Downloaded))
				}
				if st.Active != "" {
					if st.ServerStatus == "Ready" {
						return fmt.Sprintf("Ready · %s:%d", st.Settings.Host, st.Settings.Port)
					}
					return st.ServerStatus
				}
				if st.RuntimeStatus == "Ready" {
					return fmt.Sprintf("llama.cpp ready · %s:%d", st.Settings.Host, st.Settings.Port)
				}
				return st.RuntimeStatus
			}).Style(s.Grow(1), s.FontSize(11), s.TextColor(s.Palette.TextMuted), s.SingleLine(true), s.Ellipsis("…"))

			ui.Button("Install llama.cpp").Hidden(func() bool {
				return a.snapshot.Get().RuntimeStatus != "Not installed"
			}).OnClick(a.manager.EnsureRuntime)

			ui.ButtonBase().Style(ghostBtnStyle).Label("Quit").OnClick(mygo.App.Quit).Children(func() {
				ui.Text("Quit").Style(s.FontSize(11), s.TextColor(s.Palette.TextMuted))
			})
		})
	})
}

func (a *app) modelsView() {
	ui.Column().Style(s.Grow(1), s.Gap(10), s.MinHeight(0)).Children(func() {
		// Unified Fluent-style surface card (list swaps in-place with model details)
		ui.Column().Style(surfaceCard, s.Grow(1), s.MinHeight(0)).Children(func() {
			ui.Show(func() bool { return a.detailID.Get() == "" }, a.modelsListView, a.modelDetailView)
		})

		// Bottom Search & Add bar (inspired by Llama-Windows Section 3)
		ui.Row().Style(rowStyle).Children(func() {
			ui.SearchField(a.search).
				Placeholder("Search models or paste GGUF URL…").
				OnSubmit(a.addURLFromSearch).
				Label("Search models or add URL").
				Style(fieldStyle)
			ui.PrimaryButton("Add URL").
				Hidden(func() bool { return !looksLikeURLOrSpec(a.search.Get()) }).
				OnClick(a.addURLFromSearch)
		})
	})
}

func (a *app) addURLFromSearch() {
	raw := strings.TrimSpace(a.search.Peek())
	if !looksLikeURLOrSpec(raw) {
		return
	}
	if err := a.manager.AddURL(raw); err != nil {
		a.status.Set(err.Error())
		return
	}
	a.search.Set("")
	a.status.Set("")
	a.flash("Model added")
}

func (a *app) filterModels(installed bool) []engine.Model {
	st := a.snapshot.Get()
	q := strings.ToLower(strings.TrimSpace(a.search.Get()))
	isURL := looksLikeURLOrSpec(q)
	var out []engine.Model
	for _, m := range st.Models {
		isTop := m.Path != "" || m.ID == st.Downloading || m.ID == st.Active
		if isTop != installed {
			continue
		}
		if q == "" || isURL || strings.Contains(strings.ToLower(m.Name+" "+m.ID+" "+m.Description), q) {
			out = append(out, m)
		}
	}
	return out
}

func (a *app) modelsListView() {
	// Card header: "Models" + WebUI shortcut (or honest unavailable notice) + Import button
	ui.Row().Style(rowStyle, s.Padding(2, 4, 2, 4)).Children(func() {
		ui.Text("Models").Style(sectionTitle)
		ui.ButtonBase().Style(ghostBtnStyle).
			Hidden(func() bool {
				st := a.snapshot.Get()
				return st.ServerStatus != "Ready" || !st.WebUIAvailable
			}).
			Label("Open WebUI").
			OnClick(a.openWebUI).
			Children(func() {
				ui.Text("WebUI ↗").Style(s.FontSize(11), s.TextColor(s.Palette.Accent))
			})
		ui.Text("WebUI not available").Style(captionStyle).Hidden(func() bool {
			st := a.snapshot.Get()
			return st.ServerStatus != "Ready" || st.WebUIAvailable
		})
		ui.Spacer()
		ui.ButtonBase().Style(ghostBtnStyle).Label("Import GGUF").OnClick(a.importModel).Children(func() {
			ui.Text("+ Import GGUF").Style(s.FontSize(11), s.FontWeight(s.Medium), s.TextColor(s.Palette.TextMuted))
		})
	})

	ui.ScrollView().Style(s.Grow(1), s.Gap(2), s.MinHeight(0)).Children(func() {
		// Section 1: Installed / Active / Downloading models (always on top)
		ui.For(func() []engine.Model { return a.filterModels(true) }, func(m engine.Model) string { return m.ID }, a.modelRow)

		// Subtle "Browse more" divider when available models are shown
		ui.Row().Style(rowStyle, s.Padding(8, 6, 4, 6)).Hidden(func() bool {
			return len(a.filterModels(false)) == 0
		}).Children(func() {
			ui.Text("Browse more").Style(s.FontSize(11), s.FontWeight(s.Semibold), s.TextColor(s.Palette.TextMuted))
			ui.Box().Style(s.Grow(1), s.Height(1), s.Background(s.Palette.Border))
		})

		// Section 2: Available catalog models
		ui.For(func() []engine.Model { return a.filterModels(false) }, func(m engine.Model) string { return m.ID }, a.modelRow)

		// Empty state when search matches nothing
		ui.Column().Style(s.Align(s.Center), s.Padding(24, 12), s.Gap(4)).Hidden(func() bool {
			return len(a.filterModels(true)) > 0 || len(a.filterModels(false)) > 0
		}).Children(func() {
			ui.Text("No matching models").Style(s.FontSize(13), s.FontWeight(s.Medium))
			ui.Text("Try another search term, import a local GGUF, or paste a Hugging Face URL below.").Style(captionStyle)
		})
	})

	// Download progress bar inside the card footer when active
	ui.ProgressBar(func() float64 {
		st := a.snapshot.Get()
		if st.Downloading == "" {
			return 0
		}
		if st.Total <= 0 {
			return -1
		}
		return float64(st.Downloaded) / float64(st.Total)
	}).Hidden(func() bool { return a.snapshot.Get().Downloading == "" })
}

func (a *app) modelRow(initial engine.Model) {
	id := initial.ID
	ui.Row().Style(modelRowStyle).Children(func() {
		// Left clickable body -> opens in-place model details
		ui.ButtonBase().Style(
			s.Grow(1), s.MinWidth(0),
			s.Direction(s.Horizontal), s.Align(s.Center), s.Gap(10),
		).Label(cleanModelName(initial.Name)).OnClick(func() {
			a.detailID.Set(id)
		}).Children(func() {
			// Monogram tile with running/starting dot overlay
			ui.ZStack().Style(s.Width(32), s.Height(32)).Children(func() {
				ui.Box().Style(monogramTile).Children(func() {
					ui.Text(modelInitial(initial.Name)).Style(s.FontSize(13), s.FontWeight(s.Semibold), s.TextColor(s.Palette.TextMuted))
				})
				ui.Box().Style(
					s.Position(s.Absolute), s.Right(-1), s.Bottom(-1),
					s.Width(10), s.Height(10), s.Radius(5),
					s.BorderWidth(1.5), s.BorderColor(s.Palette.Surface),
					s.Background(func() s.Color {
						if a.snapshot.Get().ServerStatus == "Ready" {
							return colorGreen
						}
						return colorAmber
					}),
				).Hidden(func() bool { return a.snapshot.Get().Active != id })
			})

			// Title + metadata chips
			ui.Column().Style(s.Grow(1), s.MinWidth(0), s.Gap(3)).Children(func() {
				ui.Text(func() string {
					if m, ok := a.modelByID(id); ok {
						return cleanModelName(m.Name)
					}
					return cleanModelName(initial.Name)
				}).Style(s.FontSize(13), s.FontWeight(s.Semibold), s.SingleLine(true), s.Ellipsis("…"))

				ui.Row().Style(s.Direction(s.Horizontal), s.Align(s.Center), s.Gap(5)).Children(func() {
					if p := extractParams(initial); p != "" {
						ui.Box().Style(chipStyle).Children(func() {
							ui.Text(p).Style(chipTextStyle)
						})
					}
					if q := extractQuant(initial); q != "" {
						ui.Box().Style(chipStyle).Children(func() {
							ui.Text(q).Style(chipTextStyle)
						})
					}
					ui.Text(func() string {
						st := a.snapshot.Get()
						m, ok := a.modelByID(id)
						if !ok {
							m = initial
						}
						if st.Active == id {
							if st.ServerStatus == "Ready" {
								if sz := formatSize(m.Size); sz != "" {
									return "Running · " + sz
								}
								return "Running"
							}
							return st.ServerStatus
						}
						if st.Downloading == id {
							if st.Total > 0 {
								return fmt.Sprintf("%d%% · %s", int(float64(st.Downloaded)*100/float64(st.Total)), formatSize(st.Total))
							}
							return "Downloading…"
						}
						if sz := formatSize(m.Size); sz != "" {
							return sz
						}
						return m.Description
					}).Style(s.FontSize(11), s.TextColor(s.Palette.TextMuted), s.SingleLine(true), s.Ellipsis("…"))
				})
			})
		})

		// Right state-driven actions (clean, mutually exclusive)
		ui.PrimaryButton("Chat").Hidden(func() bool {
			st := a.snapshot.Get()
			return st.Active != id || st.ServerStatus != "Ready" || !st.WebUIAvailable
		}).OnClick(a.openWebUI)

		ui.Button(func() string {
			st := a.snapshot.Get()
			if st.Active == id {
				return "Stop"
			}
			if st.Downloading == id {
				return "Cancel"
			}
			if m, ok := a.modelByID(id); ok && m.Path != "" {
				return "Start"
			}
			return "Download"
		}).Disabled(func() bool {
			st := a.snapshot.Get()
			m, _ := a.modelByID(id)
			if st.Active == id || st.Downloading == id {
				return false
			}
			if m.Path != "" {
				return st.Active != ""
			}
			return st.Downloading != ""
		}).OnClick(func() {
			st := a.snapshot.Peek()
			if st.Active == id {
				a.manager.Stop()
				return
			}
			if st.Downloading == id {
				a.manager.CancelDownload()
				return
			}
			for _, m := range st.Models {
				if m.ID == id && m.Path != "" {
					a.manager.Start(id)
					return
				}
			}
			a.manager.Download(id)
		})
	})
}

func (a *app) modelDetailView() {
	getModel := func() engine.Model {
		if m, ok := a.modelByID(a.detailID.Get()); ok {
			return m
		}
		return engine.Model{}
	}

	ui.ScrollView().Style(s.Grow(1), s.Gap(10), s.MinHeight(0)).Children(func() {
		// Breadcrumb back button
		ui.Row().Style(rowStyle).Children(func() {
			ui.ButtonBase().Style(ghostBtnStyle, s.Direction(s.Horizontal), s.Align(s.Center), s.Gap(6)).
				Label("Back to models").OnClick(func() { a.detailID.Set("") }).Children(func() {
				ui.Text("← Models").Style(s.FontSize(12), s.FontWeight(s.Medium), s.TextColor(s.Palette.TextMuted))
			})
			ui.Spacer()
		})

		// Model Header
		ui.Row().Style(s.Direction(s.Horizontal), s.Align(s.Center), s.Gap(12), s.Padding(2, 4)).Children(func() {
			ui.Box().Style(
				s.Width(42), s.Height(42), s.Radius(9),
				s.Background(s.Palette.Background),
				s.BorderWidth(1), s.BorderColor(s.Palette.Border),
				s.Align(s.Center), s.Justify(s.Center),
			).Children(func() {
				ui.Text(func() string { return modelInitial(getModel().Name) }).Style(s.FontSize(16), s.FontWeight(s.Bold), s.TextColor(s.Palette.TextMuted))
			})
			ui.Column().Style(s.Grow(1), s.MinWidth(0), s.Gap(4)).Children(func() {
				ui.Text(func() string { return cleanModelName(getModel().Name) }).Style(s.FontSize(14), s.FontWeight(s.Semibold), s.SingleLine(true), s.Ellipsis("…"))
				ui.Text(func() string {
					m := getModel()
					var parts []string
					if p := extractParams(m); p != "" {
						parts = append(parts, p)
					}
					if q := extractQuant(m); q != "" {
						parts = append(parts, q)
					}
					if sz := formatSize(m.Size); sz != "" {
						parts = append(parts, sz)
					}
					if m.Status != "" {
						parts = append(parts, m.Status)
					}
					if len(parts) == 0 {
						return m.Description
					}
					return strings.Join(parts, " · ")
				}).Style(mutedStyle)
			})
		})

		// Path / ID caption
		ui.Text(func() string {
			m := getModel()
			if m.Path != "" {
				return m.Path
			}
			return m.ID
		}).Style(captionStyle, s.Padding(0, 6))

		ui.Divider()

		// Action rows (inspired by ModelItemDetailsView.xaml)
		ui.Column().Style(s.Gap(2)).Children(func() {
			// Start / Stop (installed models)
			ui.ButtonBase().Style(actionRowStyle).Hidden(func() bool {
				return getModel().Path == ""
			}).Disabled(func() bool {
				st := a.snapshot.Get()
				id := a.detailID.Get()
				return st.Active != "" && st.Active != id
			}).OnClick(func() {
				st := a.snapshot.Peek()
				id := a.detailID.Peek()
				if st.Active == id {
					a.manager.Stop()
				} else {
					a.manager.Start(id)
				}
			}).Children(func() {
				ui.Text(func() string {
					if a.snapshot.Get().Active == a.detailID.Get() {
						return "Stop model"
					}
					return "Start model"
				}).Style(s.Grow(1), s.FontSize(13), s.FontWeight(s.Medium))
				ui.Text(func() string {
					st := a.snapshot.Get()
					if st.Active == a.detailID.Get() {
						return st.ServerStatus
					}
					return ""
				}).Style(captionStyle)
			})

			// Open Chat in browser WebUI (when active & ready)
			ui.ButtonBase().Style(actionRowStyle).Hidden(func() bool {
				st := a.snapshot.Get()
				return st.Active != a.detailID.Get() || st.ServerStatus != "Ready"
			}).Disabled(func() bool {
				return !a.snapshot.Get().WebUIAvailable
			}).OnClick(a.openWebUI).Children(func() {
				ui.Text(func() string {
					if a.snapshot.Get().WebUIAvailable {
						return "Chat with model"
					}
					return "WebUI not available"
				}).Style(s.Grow(1), s.FontSize(13), s.FontWeight(s.Medium), s.TextColor(func() s.Color {
					if a.snapshot.Get().WebUIAvailable {
						return s.Palette.Accent
					}
					return s.Palette.TextMuted
				}))
				ui.Text(func() string {
					if a.snapshot.Get().WebUIAvailable {
						return "WebUI ↗"
					}
					return "API ready"
				}).Style(captionStyle)
			})

			// Download / Cancel (non-installed models)
			ui.ButtonBase().Style(actionRowStyle).Hidden(func() bool {
				return getModel().Path != ""
			}).Disabled(func() bool {
				st := a.snapshot.Get()
				return st.Downloading != "" && st.Downloading != a.detailID.Get()
			}).OnClick(func() {
				id := a.detailID.Peek()
				if a.snapshot.Peek().Downloading == id {
					a.manager.CancelDownload()
				} else {
					a.manager.Download(id)
				}
			}).Children(func() {
				ui.Text(func() string {
					if a.snapshot.Get().Downloading == a.detailID.Get() {
						return "Cancel download"
					}
					return "Download model"
				}).Style(s.Grow(1), s.FontSize(13), s.FontWeight(s.Medium), s.TextColor(s.Palette.Accent))
				ui.Text(func() string { return formatSize(getModel().Size) }).Style(captionStyle)
			})

			// Show in Explorer (installed models)
			ui.ButtonBase().Style(actionRowStyle).Hidden(func() bool {
				return getModel().Path == ""
			}).OnClick(func() {
				if m, ok := a.modelByID(a.detailID.Peek()); ok && m.Path != "" {
					_ = mygo.Shell.OpenPath(filepath.Dir(m.Path))
				}
			}).Children(func() {
				ui.Text("Show in Explorer").Style(s.Grow(1), s.FontSize(13))
			})

			// Copy model ID
			ui.ButtonBase().Style(actionRowStyle).OnClick(func() {
				if m, ok := a.modelByID(a.detailID.Peek()); ok {
					mygo.Clipboard.WriteText(m.ID)
					a.flash("Copied model ID")
				}
			}).Children(func() {
				ui.Text("Copy model ID").Style(s.Grow(1), s.FontSize(13))
			})

			// Build / Copy API request
			ui.ButtonBase().Style(actionRowStyle).OnClick(func() {
				mygo.Clipboard.WriteText(fmt.Sprintf("curl %s/v1/chat/completions -H 'Content-Type: application/json' -d '{\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}]}'", a.apiBase()))
				a.flash("Copied API request")
			}).Children(func() {
				ui.Text("Copy API request (curl)").Style(s.Grow(1), s.FontSize(13))
			})

			// View model page on active hub (Hugging Face or ModelScope)
			ui.ButtonBase().Style(actionRowStyle).Hidden(func() bool {
				return getModel().URL == ""
			}).OnClick(func() {
				if m, ok := a.modelByID(a.detailID.Peek()); ok && m.URL != "" {
					u := engine.ResolveDownloadURL(m.URL, a.snapshot.Peek().Settings.DownloadSource)
					if i := strings.Index(u, "/resolve/"); i >= 0 {
						u = u[:i]
					}
					_ = mygo.Shell.OpenExternal(u)
				}
			}).Children(func() {
				ui.Text("View model page").Style(s.Grow(1), s.FontSize(13))
				ui.Text("↗").Style(captionStyle)
			})
		})

		// Remove / Delete action
		ui.Column().Style(s.Gap(4)).Hidden(func() bool {
			m := getModel()
			return m.ID == "" || m.ID == a.snapshot.Get().Active || (m.Path == "" && !strings.HasPrefix(m.ID, "https://"))
		}).Children(func() {
			ui.Divider()
			ui.ButtonBase().Style(actionRowStyle).OnClick(func() {
				id := a.detailID.Peek()
				if err := a.manager.Remove(id); err != nil {
					a.status.Set(err.Error())
					return
				}
				a.detailID.Set("")
				a.flash("Model removed")
			}).Children(func() {
				ui.Text("Remove model").Style(s.Grow(1), s.FontSize(13), s.FontWeight(s.Medium), s.TextColor(colorRed))
				ui.Text(func() string { return formatSize(getModel().Size) }).Style(captionStyle)
			})
		})
	})
}

func (a *app) apiBase() string {
	return "http://" + net.JoinHostPort(engine.ClientHost(a.manager.Host()), strconv.Itoa(a.manager.Port()))
}

func (a *app) openWebUI() {
	st := a.snapshot.Peek()
	if st.ServerStatus != "Ready" {
		return
	}
	if !st.WebUIAvailable {
		a.flash("WebUI not available")
		return
	}
	_ = mygo.Shell.OpenExternal(a.apiBase())
}

func (a *app) settingsView() {
	ui.ScrollView().Style(s.Grow(1), s.Gap(10), s.MinHeight(0)).Children(func() {
		// Card 1: Runtime & Storage
		ui.Column().Style(surfaceCard).Children(func() {
			ui.Text("Runtime and storage").Style(sectionTitle)
			ui.Row().Style(rowStyle).Children(func() {
				ui.Column().Style(s.Grow(1), s.Gap(1)).Children(func() {
					ui.Text("llama.cpp build").Style(s.FontSize(12), s.FontWeight(s.Medium))
					ui.Text("Runtime used to launch models").Style(captionStyle)
				})
				ui.SelectNamed(a.runtime, runtimeOptions, func(v string) string {
					if v == "custom" {
						return "Custom path"
					}
					return "Managed download"
				}).Label("llama.cpp build").Style(s.Width(128))
			})
			ui.Column().Style(s.Gap(4)).Children(func() {
				ui.Text("llama-server.exe path (used for Custom path, or overrides Managed download)").Style(captionStyle)
				ui.Row().Style(rowStyle).Children(func() {
					ui.TextInput(a.executable).Label("llama-server.exe path").Style(fieldStyle)
					ui.Button("Browse").OnClick(a.browseRuntime)
				})
			})
			ui.Column().Style(s.Gap(4)).Children(func() {
				ui.Text("Model folder").Style(captionStyle)
				ui.Row().Style(rowStyle).Children(func() {
					ui.TextInput(a.modelsDir).Label("Model folder").Style(fieldStyle)
					ui.Button("Browse").OnClick(a.browseModels)
				})
			})
			ui.Row().Style(rowStyle).Children(func() {
				ui.Column().Style(s.Grow(1), s.Gap(1)).Children(func() {
					ui.Text("Download source").Style(s.FontSize(12), s.FontWeight(s.Medium))
					ui.Text("Model hub for catalog downloads").Style(captionStyle)
				})
				ui.SelectNamed(a.downloadSource, sourceOptions, func(v string) string {
					if v == "modelscope" {
						return "ModelScope"
					}
					return "Hugging Face"
				}).Label("Download source").Style(s.Width(128))
			})
			ui.Row().Style(rowStyle).Children(func() {
				ui.Button("Open model folder").OnClick(func() { _ = mygo.Shell.OpenPath(a.manager.ModelDir()) })
				ui.Button("Copy API request").OnClick(func() {
					mygo.Clipboard.WriteText(fmt.Sprintf("curl %s/v1/chat/completions -H 'Content-Type: application/json' -d '{\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}]}'", a.apiBase()))
					a.flash("Copied API request")
				})
			})
		})

		// Card 2: Server & Performance
		ui.Column().Style(surfaceCard).Children(func() {
			ui.Text("Server and performance").Style(sectionTitle)
			for _, f := range []struct {
				label string
				hint  string
				sig   *ui.Signal[string]
			}{
				{"Listen address", "127.0.0.1 = local, 0.0.0.0 = LAN", a.host},
				{"Port", "HTTP server port", a.port},
				{"Context tokens", "0 = automatic", a.ctx},
				{"CPU threads", "0 = automatic", a.threads},
				{"GPU layers", "-1 = all, 0 = CPU only", a.gpu},
				{"Parallel slots", "0 = automatic", a.parallel},
			} {
				ui.Row().Style(rowStyle).Children(func() {
					ui.Column().Style(s.Grow(1), s.Gap(1)).Children(func() {
						ui.Text(f.label).Style(s.FontSize(12), s.FontWeight(s.Medium))
						ui.Text(f.hint).Style(captionStyle)
					})
					ui.TextInput(f.sig).Label(f.label).Style(s.Width(116))
				})
			}
			ui.Row().Style(rowStyle).Children(func() {
				ui.Column().Style(s.Grow(1), s.Gap(1)).Children(func() {
					ui.Text("KV cache type").Style(s.FontSize(12), s.FontWeight(s.Medium))
					ui.Text("Lower precision saves VRAM").Style(captionStyle)
				})
				ui.Select(a.cacheType, cacheOptions).Label("KV cache type").Style(s.Width(116))
			})
			ui.Row().Style(rowStyle).Children(func() {
				ui.Column().Style(s.Grow(1), s.Gap(1)).Children(func() {
					ui.Text("Flash attention").Style(s.FontSize(12), s.FontWeight(s.Medium))
					ui.Text("Recommended for long context").Style(captionStyle)
				})
				ui.Select(a.flashAttention, flashOptions).Label("Flash attention").Style(s.Width(116))
			})
			ui.Text("Leave values at 0 or auto to use automatic defaults. Restart the running model to apply changes.").Style(captionStyle)
		})

		// Card 3: Application
		ui.Column().Style(surfaceCard).Children(func() {
			ui.Text("Application").Style(sectionTitle)
			ui.Switch(a.startup, "Start at Windows login")
			ui.Row().Style(rowStyle).Children(func() {
				ui.PrimaryButton("Save settings").OnClick(a.saveSettings)
				ui.Spacer()
				ui.Text("Local inference · No telemetry").Style(captionStyle)
			})
		})
	})
}

func (a *app) saveSettings() {
	v := a.settings
	v.Executable = strings.TrimSpace(a.executable.Peek())
	v.Runtime = strings.TrimSpace(a.runtime.Peek())
	v.ModelsDir = strings.TrimSpace(a.modelsDir.Peek())
	v.DownloadSource = strings.TrimSpace(a.downloadSource.Peek())
	v.Host = strings.TrimSpace(a.host.Peek())
	var err error
	if v.Port, err = strconv.Atoi(strings.TrimSpace(a.port.Peek())); err != nil {
		a.status.Set("Port must be a number")
		return
	}
	if v.Context, err = strconv.Atoi(strings.TrimSpace(a.ctx.Peek())); err != nil {
		a.status.Set("Context must be a number")
		return
	}
	if v.Threads, err = strconv.Atoi(strings.TrimSpace(a.threads.Peek())); err != nil {
		a.status.Set("Threads must be a number")
		return
	}
	if v.GPU, err = strconv.Atoi(strings.TrimSpace(a.gpu.Peek())); err != nil {
		a.status.Set("GPU layers must be a number")
		return
	}
	if v.Parallel, err = strconv.Atoi(strings.TrimSpace(a.parallel.Peek())); err != nil {
		a.status.Set("Parallel slots must be a number")
		return
	}
	v.CacheType = strings.TrimSpace(a.cacheType.Peek())
	v.FlashAttention = strings.TrimSpace(a.flashAttention.Peek())
	v.Startup = a.startup.Peek()
	if err = a.manager.Save(v); err != nil {
		a.status.Set(err.Error())
		return
	}
	if err = mygo.App.SetOpenAtLogin(v.Startup); err != nil {
		a.status.Set(err.Error())
		return
	}
	a.settings = v
	a.status.Set("")
	a.flash("Settings saved")
}

func (a *app) importModel() {
	go func() {
		paths, err := mygo.Dialog.Open(mygo.OpenDialogOptions{Parent: a.win, Title: "Import a GGUF model", Filters: []mygo.FileFilter{{Name: "GGUF models", Extensions: []string{"gguf"}}}})
		if err != nil {
			a.win.Update(func() { a.status.Set(err.Error()) })
			return
		}
		if len(paths) > 0 {
			err = a.manager.Import(paths[0])
			if err != nil {
				a.win.Update(func() { a.status.Set(err.Error()) })
			}
		}
	}()
}

func (a *app) browseRuntime() {
	go func() {
		paths, _ := mygo.Dialog.Open(mygo.OpenDialogOptions{Parent: a.win, Title: "Choose llama-server.exe", Filters: []mygo.FileFilter{{Name: "Executable", Extensions: []string{"exe"}}}})
		if len(paths) > 0 {
			a.win.Update(func() { a.executable.Set(paths[0]) })
		}
	}()
}

func (a *app) browseModels() {
	go func() {
		paths, _ := mygo.Dialog.Open(mygo.OpenDialogOptions{Parent: a.win, Title: "Choose a model folder", Directory: true})
		if len(paths) > 0 {
			a.win.Update(func() { a.modelsDir.Set(paths[0]) })
		}
	}()
}

func (a *app) refresh() {
	st := a.manager.Snapshot()
	a.snapshot.Set(st)
	if a.tray != nil {
		tip := "Llama Tray — click to open"
		if st.Active != "" {
			tip = "Llama Tray — " + st.ServerStatus
		}
		a.tray.SetToolTip(tip)
	}
}

func (a *app) show() {
	if a.win == nil {
		return
	}
	if a.tray != nil {
		b := a.tray.Bounds()
		if b.Width > 0 && b.Height > 0 {
			area := mygo.Screen.DisplayNearestPoint(mygo.Point{X: b.X + b.Width/2, Y: b.Y + b.Height/2}).WorkArea
			w := a.win.Bounds()
			x := b.X + (b.Width-w.Width)/2
			y := b.Y + b.Height + 6
			if y+w.Height > area.Y+area.Height {
				y = b.Y - w.Height - 6
			}
			x = max(area.X, min(x, area.X+max(0, area.Width-w.Width)))
			y = max(area.Y, min(y, area.Y+max(0, area.Height-w.Height)))
			a.win.SetPosition(x, y)
		} else {
			a.win.Center()
		}
	}
	a.win.Show()
	a.win.Focus()
}

func (a *app) hide() {
	if a.win != nil {
		a.win.Hide()
	}
}

func (a *app) toggle() {
	if a.win.IsVisible() {
		a.hide()
	} else {
		a.show()
	}
}

func (a *app) ready() {
	var err error
	a.tray, err = mygo.NewTray(mygo.TrayOptions{ID: "llama-tray", Icon: trayIcon(), ToolTip: "Llama Tray — click to open"})
	if err != nil {
		log.Println("tray:", err)
	}
	a.win = mygo.NewWindow(mygo.WindowOptions{Title: "Llama Tray", Width: 460, Height: 640, MinWidth: 400, MinHeight: 460, Hidden: mygo.App.WasOpenedAtLogin(), Frameless: true, SkipTaskbar: true, Content: ui.View(a.view)})
	a.win.OnClose(func(e *mygo.CloseEvent) {
		if !e.Quitting {
			e.PreventDefault()
			a.hide()
		}
	})
	if a.tray != nil {
		a.tray.OnClick(a.toggle)
		menu := mygo.NewMenu([]*mygo.MenuItem{
			{Label: "Open Llama Tray", Click: func(*mygo.MenuItem, *mygo.Window) { a.show() }},
			{Label: "Open WebUI", Click: func(*mygo.MenuItem, *mygo.Window) {
				st := a.snapshot.Peek()
				if st.ServerStatus == "Ready" && st.WebUIAvailable {
					a.openWebUI()
				} else {
					a.show()
					if st.ServerStatus == "Ready" && !st.WebUIAvailable {
						a.flash("WebUI not available")
					}
				}
			}},
			mygo.Separator(),
			{Label: "Stop model", Click: func(*mygo.MenuItem, *mygo.Window) { a.manager.Stop() }},
			mygo.Separator(),
			{Role: mygo.RoleQuit},
		})
		a.tray.OnRightClick(func() { a.tray.SetMenu(menu); defer a.tray.SetMenu(nil); a.tray.PopUpMenu() })
	}
	mygo.App.OnWillQuit(func(*mygo.QuitEvent) {
		a.manager.Close()
		mygo.GlobalShortcut.UnregisterAll()
		if a.tray != nil {
			a.tray.Destroy()
		}
	})
	go func() {
		for range a.manager.Changes() {
			if a.win != nil {
				a.win.Update(a.refresh)
			}
		}
	}()
	a.refresh()
	if err := mygo.GlobalShortcut.Register("Alt+Space", a.toggle); err != nil {
		log.Println("shortcut:", err)
	}
	if a.manager.RuntimePath() == "" {
		a.manager.EnsureRuntime()
	}
}

func trayIcon() []byte {
	im := image.NewNRGBA(image.Rect(0, 0, 32, 32))
	ink := color.NRGBA{R: 91, G: 145, B: 255, A: 255}
	for _, r := range []image.Rectangle{
		image.Rect(6, 4, 26, 8),
		image.Rect(4, 8, 8, 25),
		image.Rect(24, 8, 28, 25),
		image.Rect(8, 24, 24, 28),
		image.Rect(11, 11, 15, 15),
		image.Rect(18, 11, 22, 15),
		image.Rect(12, 19, 21, 22),
	} {
		draw.Draw(im, r, image.NewUniform(ink), image.Point{}, draw.Src)
	}
	var b bytes.Buffer
	_ = png.Encode(&b, im)
	return b.Bytes()
}

func main() {
	mygo.App.SetName("Llama Tray")
	mygo.App.SetVersion("1.0.0")
	if !mygo.App.RequestSingleInstanceLock() {
		return
	}
	dir, err := os.UserConfigDir()
	if err != nil {
		dir = os.TempDir()
	}
	dir = filepath.Join(dir, "Llama Tray")
	m := engine.New(dir)
	a := newApp(m)
	mygo.App.OnSecondInstance(func([]string, string) {
		if a.win != nil {
			a.show()
		}
	})
	mygo.App.WhenReady(a.ready)
	if err := mygo.App.Run(); err != nil {
		log.Fatal(err)
	}
}
