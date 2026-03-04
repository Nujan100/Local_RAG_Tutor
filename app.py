from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog
from typing import Optional

import customtkinter as ctk
from PIL import Image

from rag import RAGTutor, RetrievedChunk


APP_DIR = Path(__file__).resolve().parent
LEARNING_DIR = APP_DIR / "learning_materials"
DB_DIR = APP_DIR / "vector_store"


ctk.set_default_color_theme("blue")
ctk.set_appearance_mode("Light")


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _gradient_image(width: int, height: int, *, top: str, bottom: str) -> Image.Image:
    width = max(2, int(width))
    height = max(2, int(height))
    tr, tg, tb = _hex_to_rgb(top)
    br, bg, bb = _hex_to_rgb(bottom)
    img = Image.new("RGB", (width, height))
    px = img.load()
    for y in range(height):
        t = y / (height - 1)
        r = int(tr + (br - tr) * t)
        g = int(tg + (bg - tg) * t)
        b = int(tb + (bb - tb) * t)
        for x in range(width):
            px[x, y] = (r, g, b)
    return img


@dataclass
class UIMessage:
    role: str  # "user" | "assistant" | "system"
    text: str
    sources: Optional[list[RetrievedChunk]] = None


class AITutorApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title("MY ChatBot — Local Tutor")
        self.geometry("1100x760")
        self.state("zoomed")
        self.minsize(980, 650)

        self._ui_queue: queue.Queue = queue.Queue()
        self._current_theme = "Light"
        self._gradient_ctk_image = None
        self._mode_var = ctk.StringVar(value="short")  # "short" | "thinking"

        self.tutor = RAGTutor(db_dir=str(DB_DIR), llm_model="tutor", embed_model="nomic-embed-text")

        # Background gradient (updated on resize + theme switch)
        self._bg_label = ctk.CTkLabel(self, text="")
        self._bg_label.place(x=0, y=0, relwidth=1, relheight=1)

        # Root layout (sidebar | main chat | thinking panel)
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=3)
        self.grid_columnconfigure(2, weight=2)

        self.sidebar = ctk.CTkFrame(self, corner_radius=18, fg_color=("white", "#0b0b17"))
        self.sidebar.grid(row=0, column=0, sticky="nsw", padx=(16, 10), pady=16)
        self.sidebar.grid_rowconfigure(9, weight=1)

        self.main = ctk.CTkFrame(self, corner_radius=18, fg_color=("white", "#0b0b17"))
        self.main.grid(row=0, column=1, sticky="nsew", padx=(10, 16), pady=16)
        self.main.grid_rowconfigure(1, weight=1)
        self.main.grid_columnconfigure(0, weight=1)

        # Right-side thinking & code panel
        self.think_panel = ctk.CTkFrame(self, corner_radius=18, fg_color=("white", "#020617"))
        self.think_panel.grid(row=0, column=2, sticky="nse", padx=(0, 16), pady=16)
        self.think_panel.grid_rowconfigure(1, weight=1)
        self.think_panel.grid_rowconfigure(3, weight=1)

        self.think_title = ctk.CTkLabel(
            self.think_panel,
            text="Thinking",
            font=ctk.CTkFont(size=14, weight="bold"),
        )
        self.think_title.grid(row=0, column=0, padx=14, pady=(14, 4), sticky="w")

        self.think_text = ctk.CTkTextbox(self.think_panel, height=140, wrap="word", corner_radius=14)
        self.think_text.grid(row=1, column=0, padx=14, pady=(0, 8), sticky="nsew")
        self.think_text.insert("1.0", "Waiting for a question…")
        self.think_text.configure(state="disabled")

        self.code_title = ctk.CTkLabel(
            self.think_panel,
            text="Response code (detected)",
            font=ctk.CTkFont(size=13, weight="bold"),
        )
        self.code_title.grid(row=2, column=0, padx=14, pady=(4, 0), sticky="w")

        self.code_box = ctk.CTkTextbox(self.think_panel, height=140, wrap="none", corner_radius=14)
        self.code_box.grid(row=3, column=0, padx=14, pady=(0, 6), sticky="nsew")
        self.code_box.insert("1.0", "No code detected yet.")
        self.code_box.configure(state="disabled")

        self.copy_code_btn = ctk.CTkButton(
            self.think_panel,
            text="Copy code",
            width=90,
            command=self._copy_code_to_clipboard,
            corner_radius=14,
        )
        self.copy_code_btn.grid(row=4, column=0, padx=14, pady=(0, 12), sticky="e")
        self.copy_code_btn.configure(state="disabled")

        # Sidebar content
        self.brand = ctk.CTkLabel(
            self.sidebar,
            text="MY ChatBot",
            font=ctk.CTkFont(size=20, weight="bold"),
        )
        self.brand.grid(row=0, column=0, padx=16, pady=(16, 6), sticky="w")

        self.subtitle = ctk.CTkLabel(
            self.sidebar,
            text="Private • Local • RAG",
            text_color=("#335", "#aab"),
        )
        self.subtitle.grid(row=1, column=0, padx=16, pady=(0, 14), sticky="w")

        self.new_chat_btn = ctk.CTkButton(self.sidebar, text="New chat", command=self.new_chat, corner_radius=16)
        self.new_chat_btn.grid(row=2, column=0, padx=16, pady=6, sticky="ew")

        self.mode_label = ctk.CTkLabel(self.sidebar, text="Response mode", text_color=("#334155", "#cbd5f5"))
        self.mode_label.grid(row=3, column=0, padx=16, pady=(12, 0), sticky="w")

        self.mode_switch = ctk.CTkSegmentedButton(
            self.sidebar,
            values=["Short", "Thinking"],
            variable=self._mode_var,
            command=lambda v: self._on_mode_change(v),
        )
        self.mode_switch.grid(row=4, column=0, padx=16, pady=6, sticky="ew")
        self._mode_var.set("short")
        self.mode_switch.set("Short")

        self.ingest_folder_btn = ctk.CTkButton(
            self.sidebar, text="Add folder (PDFs)", command=self.ingest_folder, corner_radius=16
        )
        self.ingest_folder_btn.grid(row=5, column=0, padx=16, pady=6, sticky="ew")

        self.ingest_pdf_btn = ctk.CTkButton(self.sidebar, text="Add PDF", command=self.ingest_pdf, corner_radius=16)
        self.ingest_pdf_btn.grid(row=6, column=0, padx=16, pady=6, sticky="ew")

        self.theme_btn = ctk.CTkButton(self.sidebar, text="Toggle theme", command=self.toggle_theme, corner_radius=16)
        self.theme_btn.grid(row=7, column=0, padx=16, pady=6, sticky="ew")

        self.sources_label = ctk.CTkLabel(self.sidebar, text="Sources (last answer)", text_color=("#334155", "#cbd5f5"))
        self.sources_label.grid(row=8, column=0, padx=16, pady=(10, 0), sticky="w")

        self.sources_box = ctk.CTkTextbox(self.sidebar, height=100, corner_radius=12, wrap="word")
        self.sources_box.grid(row=9, column=0, padx=16, pady=(4, 8), sticky="nsew")
        self.sources_box.insert("1.0", "No answer yet.")
        self.sources_box.configure(state="disabled")

        self.status = ctk.CTkLabel(self.sidebar, text="Status: starting…", text_color=("#223", "#ccd"))
        self.status.grid(row=10, column=0, padx=16, pady=(4, 0), sticky="w")

        # Main header
        self.header = ctk.CTkFrame(self.main, corner_radius=18, fg_color=("white", "#0b0b17"))
        self.header.grid(row=0, column=0, sticky="ew", padx=14, pady=(14, 10))
        self.header.grid_columnconfigure(0, weight=1)

        self.header_title = ctk.CTkLabel(
            self.header, text="Ask anything from your learning materials", font=ctk.CTkFont(size=16, weight="bold")
        )
        self.header_title.grid(row=0, column=0, padx=14, pady=(12, 2), sticky="w")

        self.header_hint = ctk.CTkLabel(
            self.header,
            text="Tip: Shift+Enter for a new line • Enter to send",
            text_color=("#445", "#aab"),
        )
        self.header_hint.grid(row=1, column=0, padx=14, pady=(0, 12), sticky="w")

        # Chat area
        self.chat = ctk.CTkScrollableFrame(self.main, corner_radius=18, fg_color=("white", "#0b0b17"))
        self.chat.grid(row=1, column=0, sticky="nsew", padx=14, pady=(0, 10))

        # Input area
        
        self.composer = ctk.CTkFrame(self.main, corner_radius=18, fg_color=("white", "#0b0b17"))
        self.composer.grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 14))
        self.composer.grid_columnconfigure(0, weight=1)

        self.input = ctk.CTkTextbox(self.composer, height=80, corner_radius=16, wrap="word")
        self.input.grid(row=0, column=0, padx=(14, 10), pady=14, sticky="ew")
        self.input.bind("<Return>", self._on_enter)
        self.input.bind("<Shift-Return>", self._on_shift_enter)

        self.send_btn = ctk.CTkButton(self.composer, text="Send", width=120, command=self.send, corner_radius=16)
        self.send_btn.grid(row=0, column=1, padx=(0, 14), pady=14, sticky="e")

        # State
        self._assistant_current_label: Optional[ctk.CTkLabel] = None
        self._assistant_sources: Optional[list[RetrievedChunk]] = None

        # Start background tasks
        self.after(50, self._drain_ui_queue)
        self.bind("<Configure>", self._on_resize)
        self._apply_theme(self._current_theme)
        self._boot_ingest_learning_materials()

        self._add_system_message("Ready. Your Ollama model is set to `tutor`.")

    # ---------- Theming ----------
    def _apply_theme(self, theme: str) -> None:
        self._current_theme = theme
        ctk.set_appearance_mode("Dark" if theme == "Dark" else "Light")
        self._update_gradient()

    def toggle_theme(self) -> None:
        self._apply_theme("Dark" if self._current_theme == "Light" else "Light")

    def _update_gradient(self) -> None:
        w = max(980, self.winfo_width())
        h = max(650, self.winfo_height())
        if self._current_theme == "Light":
            img = _gradient_image(w, h, top="#f1f5f9", bottom="#c7d2fe")  # softer bluish
        else:
            img = _gradient_image(w, h, top="#020617", bottom="#4c1d95")  # deep purple
        self._gradient_ctk_image = ctk.CTkImage(light_image=img, dark_image=img, size=(w, h))
        self._bg_label.configure(image=self._gradient_ctk_image)
        self._bg_label.lower()

    def _on_resize(self, _event=None) -> None:
        # Resize events can be very frequent; debounce via after().
        if hasattr(self, "_resize_job") and self._resize_job is not None:
            try:
                self.after_cancel(self._resize_job)
            except Exception:
                pass
        self._resize_job = self.after(120, self._update_gradient)

    # ---------- Chat UI ----------
    def _bubble(self, *, role: str, text: str) -> ctk.CTkLabel:
        if role == "user":
            fg = ("#1f6aff", "#2563eb")
            anchor = "e"
        elif role == "assistant":
            fg = ("#6d28d9", "#7c3aed")
            anchor = "w"
        else:
            fg = ("#e5e7eb", "#111827")
            anchor = "w"

        lbl = ctk.CTkLabel(
            self.chat,
            text=text,
            justify="left",
            wraplength=740,
            fg_color=fg,
            text_color=("white", "white") if role in ("user", "assistant") else ("#111", "#e5e7eb"),
            corner_radius=18,
            padx=14,
            pady=10,
        )
        lbl.pack(anchor=anchor, pady=8, padx=12)
        return lbl

    def _add_system_message(self, text: str) -> None:
        self._bubble(role="system", text=text)

    def new_chat(self) -> None:
        for child in self.chat.winfo_children():
            child.destroy()
        self._assistant_current_label = None
        self._assistant_sources = None
        self._add_system_message("New chat started.")
        self._set_thinking_text("Waiting for a question…")
        self._set_sources_text("No answer yet.")
        self._set_code_text("No code detected yet.", disable_button=True)

    def _on_mode_change(self, value: str) -> None:
        if value.lower().startswith("short"):
            self._mode_var.set("short")
            self.status.configure(text="Status: ready (Short mode)")
        else:
            self._mode_var.set("thinking")
            self.status.configure(text="Status: ready (Thinking mode)")

    # ---------- Input ----------
    def _on_shift_enter(self, _event=None):
        self.input.insert("insert", "\n")
        return "break"

    def _on_enter(self, _event=None):
        self.send()
        return "break"

    def send(self) -> None:
        text = self.input.get("1.0", "end").strip()
        if not text:
            return
        self.input.delete("1.0", "end")
        self._bubble(role="user", text=text)

        # Create an assistant bubble immediately (for streaming updates)
        self._assistant_current_label = self._bubble(role="assistant", text="...")
        self._assistant_sources = None

        mode = self._mode_var.get()
        # Normalize to internal values
        mode = "short" if str(mode).lower().startswith("short") else "thinking"
        self._mode_var.set(mode)
        human_mode = "Thinking" if mode == "thinking" else "Short"
        self.status.configure(text=f"Status: thinking… ({human_mode} mode)")
        self._set_thinking_text(f"Retrieving context…\nMode: {human_mode}")

        threading.Thread(target=self._worker_answer_stream, args=(text, mode), daemon=True).start()

    # ---------- RAG ingestion ----------
    def _boot_ingest_learning_materials(self) -> None:
        if not LEARNING_DIR.exists():
            self.status.configure(text=f"Status: missing {LEARNING_DIR.name}/")
            return
        threading.Thread(target=self._worker_ingest, args=(str(LEARNING_DIR),), daemon=True).start()

    def ingest_pdf(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("PDF Files", "*.pdf")])
        if not path:
            return
        threading.Thread(target=self._worker_ingest, args=(path,), daemon=True).start()

    def ingest_folder(self) -> None:
        path = filedialog.askdirectory()
        if not path:
            return
        threading.Thread(target=self._worker_ingest, args=(path,), daemon=True).start()

    # ---------- Workers (background threads) ----------
    def _worker_ingest(self, path: str) -> None:
        self._ui_queue.put(("status", f"Status: ingesting {Path(path).name}…"))
        try:
            stats = self.tutor.ingest(path)
            self._ui_queue.put(
                ("system", f"Knowledge updated: {stats['pdfs']} PDFs, {stats['added_chunks']} chunks added.")
            )
            self._ui_queue.put(("status", "Status: ready"))
        except Exception as e:
            self._ui_queue.put(("system", f"Ingest failed: {e}"))
            self._ui_queue.put(("status", "Status: error (see message)"))

    def _worker_answer_stream(self, query: str, mode: str) -> None:
        try:
            is_short = mode == "short"
            k = 2 if is_short else 6
            style = "short" if is_short else "detailed"
            full = ""
            last_sources = None
            self._ui_queue.put(("thinking_set", f"Mode: {'Short' if mode == 'short' else 'Thinking'}\n\nRetrieving documents…"))
            for part, sources in self.tutor.stream_answer(query, k=k, style=style):
                if last_sources is None and sources:
                    # first retrieval finished
                    src_lines = []
                    for i, c in enumerate(sources, start=1):
                        name = Path(c.source).name
                        page = f" p.{c.page}" if c.page is not None else ""
                        src_lines.append(f"[{i}] {name}{page}")
                    self._ui_queue.put(("sources_set", "\n".join(src_lines) or "No sources."))
                    self._ui_queue.put(("thinking_set", "Generating answer…"))
                full += part
                last_sources = sources
                self._ui_queue.put(("assistant_update", full))
                self._ui_queue.put(("thinking_preview", full))
            self._ui_queue.put(("assistant_done", last_sources))
            self._ui_queue.put(("status", "Status: ready"))
            self._ui_queue.put(("thinking_set", "Done. Ask another question or switch modes."))
        except Exception as e:
            self._ui_queue.put(("assistant_update", f"Sorry — I hit an error:\n{e}"))
            self._ui_queue.put(("assistant_done", None))
            self._ui_queue.put(("status", "Status: error (see message)"))
            self._ui_queue.put(("thinking_set", f"Error while answering:\n{e}"))

    # ---------- UI queue (main thread) ----------
    def _drain_ui_queue(self) -> None:
        try:
            while True:
                kind, payload = self._ui_queue.get_nowait()
                if kind == "status":
                    self.status.configure(text=str(payload))
                elif kind == "system":
                    self._add_system_message(str(payload))
                elif kind == "assistant_update":
                    if self._assistant_current_label is not None:
                        self._assistant_current_label.configure(text=str(payload))
                elif kind == "assistant_done":
                    self._assistant_sources = payload
                    self._maybe_add_sources(payload)
                    if self._assistant_current_label is not None:
                        final_answer = self._assistant_current_label.cget("text")
                        self._update_code_view(final_answer)
                elif kind == "thinking_set":
                    self._set_thinking_text(str(payload))
                elif kind == "thinking_preview":
                    self._set_thinking_preview(str(payload))
                elif kind == "sources_set":
                    self._set_sources_text(str(payload))
        except queue.Empty:
            pass
        self.after(50, self._drain_ui_queue)

    def _set_thinking_text(self, text: str) -> None:
        self.think_text.configure(state="normal")
        self.think_text.delete("1.0", "end")
        self.think_text.insert("1.0", text)
        self.think_text.configure(state="disabled")

    def _set_thinking_preview(self, answer_text: str) -> None:
        # Show a short live preview of the answer being streamed
        preview = answer_text.strip()
        if len(preview) > 600:
            preview = preview[:600].rsplit(" ", 1)[0] + "…"
        self._set_thinking_text("Generating answer…\n\n" + preview)

    def _set_sources_text(self, text: str) -> None:
        self.sources_box.configure(state="normal")
        self.sources_box.delete("1.0", "end")
        self.sources_box.insert("1.0", text or "No sources.")
        self.sources_box.configure(state="disabled")

    def _set_code_text(self, text: str, disable_button: bool = False) -> None:
        self.code_box.configure(state="normal")
        self.code_box.delete("1.0", "end")
        self.code_box.insert("1.0", text or "")
        self.code_box.configure(state="disabled")
        self.copy_code_btn.configure(state=("disabled" if disable_button or not text.strip() else "normal"))

    def _update_code_view(self, answer_text: str) -> None:
        # Simple parser for fenced code blocks (```python ... ``` or ``` ... ```)
        text = answer_text or ""
        lines = text.splitlines()
        capturing = False
        code_lines: list[str] = []

        for line in lines:
            stripped = line.strip()
            if not capturing:
                if stripped.startswith("```"):
                    # Start of code block
                    capturing = True
                continue
            else:
                if stripped.startswith("```"):
                    break
                code_lines.append(line)

        code = "\n".join(code_lines).strip()
        if not code:
            self._set_code_text("No code detected in the last response.", disable_button=True)
        else:
            self._set_code_text(code, disable_button=False)

    def _copy_code_to_clipboard(self) -> None:
        code = self.code_box.get("1.0", "end").strip()
        if not code:
            return
        try:
            self.clipboard_clear()
            self.clipboard_append(code)
        except Exception:
            # Clipboard failures should not crash the app
            pass

    def _maybe_add_sources(self, sources: Optional[list[RetrievedChunk]]) -> None:
        if not sources:
            self._set_sources_text("No sources.")
            return
        lines = []
        for i, c in enumerate(sources, start=1):
            name = Path(c.source).name
            page = f" p.{c.page}" if c.page is not None else ""
            lines.append(f"[{i}] {name}{page}")
        self._set_sources_text("\n".join(lines))


if __name__ == "__main__":
    app = AITutorApp()
    app.mainloop()