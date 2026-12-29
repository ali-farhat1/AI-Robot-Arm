import ast
import json
import subprocess
import time
import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk
from pathlib import Path

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, String

# ---------------------------------------------------------------------------
# Design tokens. This reads like an instrument panel for Skye, not a generic
# chat app: a graphite console, one signal color per speaker, and a mono
# typeface reserved for status/telemetry so it feels like readouts rather
# than decoration.
# ---------------------------------------------------------------------------
BG_ROOT = "#14171A"      # window background
BG_PANEL = "#1B2027"     # chat transcript panel
BG_INPUT = "#20262E"     # input field / status strip
BORDER = "#2A313B"       # hairline dividers, idle borders

TEXT_PRIMARY = "#E6E9ED"
TEXT_MUTED = "#7A8593"

ACCENT_SKYE = "#5EC8D8"      # Skye's own color -- cyan, "sky"
ACCENT_SKYE_DIM = "#31606A"  # dim phase of the pulse
ACCENT_USER = "#E3B341"      # the human operator's color
ACCENT_READY = "#4ADE80"     # idle / connected
ACCENT_ERROR = "#E5484D"     # cancel / error

PLACEHOLDER_TEXT = "Type a command for Skye\u2026"


# ---------------------------------------------------------------------------
# SHARED API KEY LOCATION
# ---------------------------------------------------------------------------
# Both robot_ui and robot_ai use this same per-user file. Do not use a path
# relative to either ROS package: they are separate packages and may be
# installed into different locations.
PROJECT_DIR = Path.home() / "ros2_arm"
API_KEYS_FILE =  PROJECT_DIR / "config" / "api_keys" /"api_keys.env"


# ---------------------------------------------------------------------------
# CONTROL SIGNAL REGISTRY
# ---------------------------------------------------------------------------
# Add new signals here. "prompt_user" controls whether the signal opens or
# requests a user-facing interaction. "handler" names the method below.
#
# Handlers receive the text after the signal name, if any.
CONTROL_SIGNALS = {
    "API_KEY_ERROR": {
        "prompt_user": True,
        "handler": "_prompt_for_api_key",
    },
    "ROBOT_BUSY": {
        "prompt_user": False,
        "handler": "_handle_robot_busy",
    },
    "ROBOT_READY": {
        "prompt_user": False,
        "handler": "_handle_robot_ready",
    },
    "BRAIN_PONG": {
        "prompt_user": False,
        "handler": "_handle_brain_pong",
    },
}


class RobotUI(Node):

    def __init__(self):
        super().__init__("robot_ui")

        self.waiting = False
        self.status_active = False

        # Brain heartbeat: the UI pings every 10 seconds and expects a
        # BRAIN_PONG within 3 seconds.
        self._brain_online = False
        self._heartbeat_pending = False
        self._heartbeat_id = 0
        self._heartbeat_pending_id = None
        self._heartbeat_timeout_job = None
        self._heartbeat_interval_ms = 10_000
        self._heartbeat_timeout_ms = 8000
        self._robot_busy = False
        self._pulse_state = False
        self._resize_job = None
        self._current_bucket = None
        self._placeholder_active = False
        self._dot_revert_job = None
        self.api_key_window = None

        # Create the shared configuration directory. The key file itself is
        # created when the user saves a key.
        PROJECT_DIR.mkdir(parents=True, exist_ok=True)

        # --- ROS Subscribers & Publishers ---
        self.ai_sub = self.create_subscription(String, "/ai/response", self.ai_callback, 10)
        self.ai_pub = self.create_publisher(String, "/ai/request", 10)
        self.status_sub = self.create_subscription(String, "/robot/status", self.status_callback, 10)

        self.control_pub = self.create_publisher(String, "/control_signal", 10)

        # Voice input: the mic button tells ears.py to listen or not, and
        # ears.py sends back what it heard so it shows in the chat.
        self.mic_on = False
        self.mic_pub = self.create_publisher(Bool, "/mic/enabled", 10)
        self.voice_sub = self.create_subscription(
            String, "/voice/transcript", self.voice_callback, 10
        )
        self.control_sub = self.create_subscription(
            String, "/control_signal", self.control_subscriber_callback, 10
        )

        # --- Window setup, sized relative to the real screen ---
        self.root = tk.Tk()
        self.root.withdraw()
        self.root.title("Skye")
        self.root.configure(bg=BG_ROOT)

        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        base_w, base_h = 1920, 1080
        self.scale = min(screen_w / base_w, screen_h / base_h)
        self.scale = max(0.55, min(self.scale, 1.6))

        win_w = max(int(screen_w * 0.6), 640)
        win_h = max(int(screen_h * 0.65), 460)
        x = (screen_w - win_w) // 2
        y = (screen_h - win_h) // 2
        self.root.geometry(f"{win_w}x{win_h}+{x}+{y}")
        self.root.minsize(int(win_w * 0.55), int(win_h * 0.55))

        # Pick real, available fonts instead of assuming a Windows font
        # exists on whatever machine this actually runs on.
        families = set(tkfont.families(self.root))
        self.font_sans = self._first_available(
            families, ["Inter", "Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"]
        )
        self.font_mono = self._first_available(
            families, ["Cascadia Code", "JetBrains Mono", "Consolas", "DejaVu Sans Mono", "Courier New"]
        )

        self._setup_ttk_style()

        self.root.grid_rowconfigure(0, weight=0)
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_rowconfigure(2, weight=0)
        self.root.grid_columnconfigure(0, weight=1)

        self._build_header()
        self._build_chat()
        self._build_input_bar()

        self.root.bind("<Configure>", self._on_resize)

        self.root.deiconify()
        self.root.after(50, self.spin_ros)
        self.root.after(1_000, self._heartbeat_tick)
        self.root.mainloop()

    # --- scaling helpers ---

    def sp(self, px):
        return max(1, int(px * self.scale))

    def sf(self, pt):
        return max(8, int(pt * self.scale))

    @staticmethod
    def _first_available(available, preferred):
        for name in preferred:
            if name in available:
                return name
        return preferred[-1]

    # --- ttk theming (clam gives consistent, fully-styleable flat widgets) ---

    def _setup_ttk_style(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")

        style.configure(
            "Skye.TEntry",
            fieldbackground=BG_INPUT,
            foreground=TEXT_PRIMARY,
            insertcolor=TEXT_PRIMARY,
            bordercolor=BORDER,
            lightcolor=BORDER,
            darkcolor=BORDER,
            borderwidth=1,
            relief="flat",
            padding=self.sp(10),
        )
        style.map(
            "Skye.TEntry",
            bordercolor=[("focus", ACCENT_SKYE), ("disabled", BORDER)],
            lightcolor=[("focus", ACCENT_SKYE)],
            darkcolor=[("focus", ACCENT_SKYE)],
            fieldbackground=[("disabled", BG_ROOT)],
        )

        def button_style(name, color):
            style.configure(
                name,
                background=BG_ROOT,
                foreground=color,
                bordercolor=color,
                borderwidth=1,
                relief="flat",
                padding=(self.sp(16), self.sp(9)),
                font=(self.font_mono, self.sf(11)),
            )
            style.map(
                name,
                background=[("active", color), ("disabled", BG_ROOT)],
                foreground=[("active", BG_ROOT), ("disabled", BORDER)],
                bordercolor=[("disabled", BORDER)],
            )

        button_style("Send.TButton", ACCENT_SKYE)
        button_style("Cancel.TButton", ACCENT_ERROR)
        button_style("Clear.TButton", TEXT_MUTED)

        style.configure(
            "Skye.Vertical.TScrollbar",
            background=BG_PANEL,
            troughcolor=BG_PANEL,
            bordercolor=BG_PANEL,
            arrowsize=self.sp(12),
            arrowcolor=TEXT_MUTED,
            relief="flat",
        )
        style.map("Skye.Vertical.TScrollbar", background=[("active", BORDER)])

    # --- layout construction ---

    def _build_header(self):
        header = tk.Frame(self.root, bg=BG_ROOT)
        header.grid(row=0, column=0, sticky="ew", padx=self.sp(24), pady=(self.sp(18), self.sp(12)))
        header.columnconfigure(0, weight=1)

        title_block = tk.Frame(header, bg=BG_ROOT)
        title_block.grid(row=0, column=0, sticky="w")

        tk.Label(
            title_block, text="Skye", bg=BG_ROOT, fg=TEXT_PRIMARY,
            font=(self.font_sans, self.sf(26), "bold"),
        ).pack(anchor="w")
        tk.Label(
            title_block, text="robot control console", bg=BG_ROOT, fg=TEXT_MUTED,
            font=(self.font_mono, self.sf(11)),
        ).pack(anchor="w")

        status_block = tk.Frame(header, bg=BG_ROOT)
        status_block.grid(row=0, column=1, sticky="e")

        self.dot_canvas = tk.Canvas(
            status_block, width=self.sp(10), height=self.sp(10), bg=BG_ROOT, highlightthickness=0
        )
        self.dot = self.dot_canvas.create_oval(0, 0, self.sp(10), self.sp(10), fill=ACCENT_READY, outline="")
        self.dot_canvas.pack(side="left", padx=(0, self.sp(8)))

        self.header_status_label = tk.Label(
            status_block, text="ready", bg=BG_ROOT, fg=TEXT_MUTED, font=(self.font_mono, self.sf(11))
        )
        self.header_status_label.pack(side="left")

        divider = tk.Frame(self.root, bg=BORDER, height=1)
        divider.grid(row=0, column=0, sticky="sew", padx=self.sp(24))
        self._divider_top = divider

    def _build_chat(self):
        wrap = tk.Frame(self.root, bg=BG_ROOT)
        wrap.grid(row=1, column=0, sticky="nsew", padx=self.sp(24), pady=self.sp(14))
        wrap.grid_rowconfigure(0, weight=1)
        wrap.grid_columnconfigure(0, weight=1)

        self.chat_scroll = ttk.Scrollbar(wrap, style="Skye.Vertical.TScrollbar")
        self.chat_scroll.grid(row=0, column=1, sticky="ns")

        self.chat = tk.Text(
            wrap, bg=BG_PANEL, fg=TEXT_PRIMARY, insertbackground=TEXT_PRIMARY,
            wrap="word", relief="flat", bd=0,
            font=(self.font_sans, self.sf(14)),
            padx=self.sp(24), pady=self.sp(20),
            yscrollcommand=self.chat_scroll.set,
            highlightthickness=1, highlightbackground=BORDER, highlightcolor=BORDER,
        )
        self.chat.grid(row=0, column=0, sticky="nsew")
        self.chat_scroll.config(command=self.chat.yview)
        self.chat.config(state="disabled")

        self._configure_chat_tags()

    def _configure_chat_tags(self):
        c = self.chat
        c.tag_config("rule_user", foreground=ACCENT_USER, font=(self.font_mono, self.sf(13)))
        c.tag_config("rule_robot", foreground=ACCENT_SKYE, font=(self.font_mono, self.sf(13)))
        c.tag_config("name_user", foreground=ACCENT_USER, font=(self.font_mono, self.sf(12), "bold"))
        c.tag_config("name_robot", foreground=ACCENT_SKYE, font=(self.font_mono, self.sf(12), "bold"))
        c.tag_config("timestamp", foreground=TEXT_MUTED, font=(self.font_mono, self.sf(10)))
        c.tag_config(
            "body", foreground=TEXT_PRIMARY, font=(self.font_sans, self.sf(14)),
            lmargin1=self.sp(20), lmargin2=self.sp(20), spacing3=self.sp(14),
        )
        c.tag_config(
            "status_dot", foreground=ACCENT_SKYE, font=(self.font_mono, self.sf(12)),
        )
        c.tag_config(
            "status_text", foreground=TEXT_MUTED, font=(self.font_mono, self.sf(11)),
            background=BG_INPUT, spacing1=self.sp(6), spacing3=self.sp(6),
        )
        c.tag_config(
            "system", foreground=ACCENT_ERROR, font=(self.font_mono, self.sf(11)),
            spacing1=self.sp(4), spacing3=self.sp(10),
        )

    def _build_input_bar(self):
        divider = tk.Frame(self.root, bg=BORDER, height=1)
        divider.grid(row=2, column=0, sticky="new", padx=self.sp(24))

        bottom = tk.Frame(self.root, bg=BG_ROOT)
        bottom.grid(row=2, column=0, sticky="ew", padx=self.sp(24), pady=self.sp(16))
        bottom.columnconfigure(0, weight=1)
        self.bottom = bottom

        self.entry = ttk.Entry(bottom, style="Skye.TEntry", font=(self.font_sans, self.sf(14)))
        self.entry.grid(row=0, column=0, sticky="ew", padx=(0, self.sp(10)))
        self.entry.bind("<Return>", self.send_message)
        self.entry.bind("<FocusIn>", self._on_entry_focus_in)
        self.entry.bind("<FocusOut>", self._on_entry_focus_out)
        self._show_placeholder()

        self.btn_mic = ttk.Button(bottom, text="\U0001F399 Mic: Off", style="Send.TButton", command=self.toggle_mic)
        self.btn_mic.grid(row=0, column=1, padx=self.sp(4))

        self.btn_send = ttk.Button(bottom, text="\u2192 Send", style="Send.TButton", command=self.send_message)
        self.btn_send.grid(row=0, column=2, padx=self.sp(4))

        self.btn_cancel = ttk.Button(bottom, text="\u2715 Cancel", style="Cancel.TButton", command=self.cancel_wait)
        self.btn_cancel.grid(row=0, column=3, padx=self.sp(4))

        self.btn_clear = ttk.Button(bottom, text="\u21ba Clear", style="Clear.TButton", command=self.clear_chat)
        self.btn_clear.grid(row=0, column=4, padx=(self.sp(4), 0))

    # --- placeholder text for the entry ---

    def _show_placeholder(self):
        self.entry.delete(0, tk.END)
        self.entry.insert(0, PLACEHOLDER_TEXT)
        self.entry.configure(foreground=TEXT_MUTED)
        self._placeholder_active = True

    def _on_entry_focus_in(self, event=None):
        if self._placeholder_active:
            self.entry.delete(0, tk.END)
            self.entry.configure(foreground=TEXT_PRIMARY)
            self._placeholder_active = False

    def _on_entry_focus_out(self, event=None):
        if not self.entry.get():
            self._show_placeholder()

    def _entry_text(self):
        return "" if self._placeholder_active else self.entry.get().strip()

    # --- responsive rescaling on live resize ---

    def _on_resize(self, event):
        if event.widget is not self.root:
            return
        if self._resize_job is not None:
            self.root.after_cancel(self._resize_job)
        self._resize_job = self.root.after(150, self._apply_responsive_scale)

    def _apply_responsive_scale(self):
        self._resize_job = None
        width = self.root.winfo_width()

        if width < 700:
            bucket, factor = "small", 0.85
        elif width < 1100:
            bucket, factor = "medium", 1.0
        else:
            bucket, factor = "large", 1.2

        if bucket == self._current_bucket:
            return
        self._current_bucket = bucket
        s = self.scale * factor

        def f(pt, weight=""):
            size = max(8, int(pt * s))
            return (self.font_sans, size, weight) if weight else (self.font_sans, size)

        def m(pt, weight=""):
            size = max(8, int(pt * s))
            return (self.font_mono, size, weight) if weight else (self.font_mono, size)

        self.chat.config(font=f(14))
        self.entry.config(font=f(14))
        self.chat.tag_config("name_user", font=m(12, "bold"))
        self.chat.tag_config("name_robot", font=m(12, "bold"))
        self.chat.tag_config("body", font=f(14))
        self.chat.tag_config("timestamp", font=m(10))
        self.chat.tag_config("status_text", font=m(11))
        self.chat.tag_config("system", font=m(11))

    # --- chat / status rendering ---

    def add_message(self, sender, text):
        self.clear_inline_status()

        self.chat.config(state="normal")
        ts = time.strftime("%H:%M")
        if sender == "You":
            self.chat.insert(tk.END, "\u2503 ", "rule_user")
            self.chat.insert(tk.END, "You", "name_user")
        else:
            self.chat.insert(tk.END, "\u2503 ", "rule_robot")
            self.chat.insert(tk.END, "Skye", "name_robot")
        self.chat.insert(tk.END, f"   {ts}\n", "timestamp")
        self.chat.insert(tk.END, f"{text}\n", "body")
        self.chat.config(state="disabled")
        self.chat.see(tk.END)

    def show_inline_status(self, text):
        starting = not self.status_active
        self.clear_inline_status()

        self.chat.config(state="normal")
        self.chat.insert(tk.END, "\u25cf ", "status_dot")
        self.chat.insert(tk.END, f"{text}\n", "status_text")
        self.status_active = True
        self.chat.config(state="disabled")
        self.chat.see(tk.END)

        if starting:
            self._pulse()

    def clear_inline_status(self):
        if not self.status_active:
            return

        self.chat.config(state="normal")
        while True:
            ranges = self.chat.tag_ranges("status_dot") or self.chat.tag_ranges("status_text")
            if not ranges:
                break
            start = str(ranges[0])
            self.chat.delete(start, self.chat.index(f"{start} lineend +1c"))
        self.status_active = False
        self.chat.config(state="disabled")

    def _pulse(self):
        if not self.status_active:
            return
        self._pulse_state = not self._pulse_state
        color = ACCENT_SKYE if self._pulse_state else ACCENT_SKYE_DIM
        self.chat.tag_config("status_dot", foreground=color)
        self.dot_canvas.itemconfig(self.dot, fill=color)
        self.root.after(500, self._pulse)

    def clear_chat(self):
        self.chat.config(state="normal")
        self.chat.delete("1.0", tk.END)
        self.chat.config(state="disabled")
        self.status_active = False

    def _set_dot(self, color, label):
        if self._dot_revert_job is not None:
            self.root.after_cancel(self._dot_revert_job)
            self._dot_revert_job = None
        self.dot_canvas.itemconfig(self.dot, fill=color)
        self.header_status_label.config(text=label)

    def toggle_input(self, state):
        self.entry.configure(state=state)

    def cancel_wait(self):
        if not self.waiting:
            return

        self.waiting = False
        self.clear_inline_status()
        self.toggle_input("normal")
        self._set_dot(ACCENT_ERROR, "cancelled")
        self._dot_revert_job = self.root.after(900, lambda: self._set_dot(ACCENT_READY, "ready"))

        self.chat.config(state="normal")
        self.chat.insert(tk.END, "\u2715 Request cancelled\n\n", "system")
        self.chat.config(state="disabled")
        self.chat.see(tk.END)

    # --- control-signal communication ---

    def control_publisher_formatter(self, message):
        """Publish a control signal marked as coming from the UI."""
        msg = String()
        msg.data = f"Sender: ui |{message}"
        self.control_pub.publish(msg)

    def control_subscriber_callback(self, msg):
        """Dispatch incoming control signals using CONTROL_SIGNALS."""
        raw_data = msg.data
        sender_part, separator, payload = raw_data.partition("|")

        if not separator:
            self.get_logger().warning(
                f"Ignoring malformed control signal: {raw_data!r}"
            )
            return

        sender = sender_part.replace("Sender:", "", 1).strip().lower()
        payload = payload.strip()

        # Ignore this UI's own messages.
        if sender == "ui":
            return

        if not payload:
            self.get_logger().warning("Ignoring empty control signal")
            return

        # The signal name is the first token, optionally followed by
        # ': details'. This leaves the remaining payload available to handlers.
        signal, separator, details = payload.partition(":")
        signal = signal.strip()
        details = details.strip() if separator else ""

        config = CONTROL_SIGNALS.get(signal)
        if config is None:
            self.get_logger().warning(
                f"Unknown control signal {signal!r} from {sender!r}"
            )
            return

        handler_name = config.get("handler")
        handler = getattr(self, handler_name, None) if handler_name else None

        if not callable(handler):
            self.get_logger().error(
                f"No callable handler configured for control signal {signal!r}"
            )
            return

        # Prompting handlers are deferred through Tkinter's event queue.
        # Non-prompt handlers run directly; spin_ros() currently calls ROS
        # callbacks from the Tk event loop, so both paths are on the UI thread.
        if config.get("prompt_user", False):
            self.root.after(0, handler, details)
        else:
            handler(details)

    # --- control-signal handlers ---

    def _prompt_for_api_key(self, details=""):
        """Open a dialog asking the user for their Groq API key."""
        if self.api_key_window is not None:
            try:
                if self.api_key_window.winfo_exists():
                    self.api_key_window.lift()
                    self.api_key_window.focus_force()
                    return
            except tk.TclError:
                self.api_key_window = None

        window = tk.Toplevel(self.root)
        self.api_key_window = window
        window.title("Groq API key")
        window.configure(bg=BG_ROOT)
        window.resizable(False, False)
        window.transient(self.root)

        width, height = self.sp(540), self.sp(310)
        x = (window.winfo_screenwidth() - width) // 2
        y = (window.winfo_screenheight() - height) // 2
        window.geometry(f"{width}x{height}+{x}+{y}")

        tk.Label(
            window,
            text="GROQ API KEY REQUIRED",
            bg=BG_ROOT,
            fg=ACCENT_SKYE,
            font=(self.font_mono, self.sf(15), "bold"),
        ).pack(pady=(self.sp(26), self.sp(10)))

        description = (
            "Skye cannot connect to GROQ until an API key is provided."
        )
        tk.Label(
            window,
            text=description,
            bg=BG_ROOT,
            fg=TEXT_MUTED,
            font=(self.font_sans, self.sf(10)),
            wraplength=self.sp(450),
        ).pack(padx=self.sp(25), pady=(0, self.sp(16)))

        key_entry = ttk.Entry(
            window,
            style="Skye.TEntry",
            show="*",
            width=48,
            font=(self.font_sans, self.sf(12)),
        )
        key_entry.pack(padx=self.sp(28), fill="x")
        key_entry.focus_set()

        error_label = tk.Label(
            window,
            text="",
            bg=BG_ROOT,
            fg=ACCENT_ERROR,
            font=(self.font_mono, self.sf(9)),
            wraplength=self.sp(450),
        )
        error_label.pack(pady=(self.sp(8), 0))

        def save_api_key():
            api_key = key_entry.get().strip()

            if not api_key:
                error_label.config(text="Please enter an API key.")
                key_entry.focus_set()
                return

            try:
                PROJECT_DIR.mkdir(parents=True, exist_ok=True)

                # This application currently stores one key. Write it as a
                # dotenv-compatible KEY=value line and restrict file access
                # to the current user on systems that support chmod.
                with API_KEYS_FILE.open("w", encoding="utf-8") as key_file:
                    key_file.write(f"GROQ_API_KEY={api_key}\n")

                try:
                    API_KEYS_FILE.chmod(0o600)
                except OSError:
                    self.get_logger().warning(
                        "Could not restrict API-key file permissions"
                    )

            except OSError as error:
                error_label.config(text=f"Could not save API key: {error}")
                return

            # Do not publish the key itself over ROS. The Brain reads the
            # shared file after receiving this acknowledgement.
            self.control_publisher_formatter("API_KEY_PROVIDED")

            window.grab_release()
            window.destroy()
            self.api_key_window = None

            self.add_message(
                "Robot",
                "GROQ API key saved. Skye has been notified to reload it.",
            )

        button_row = tk.Frame(window, bg=BG_ROOT)
        button_row.pack(pady=self.sp(16))

        ttk.Button(
            button_row,
            text="Save API Key",
            style="Send.TButton",
            command=save_api_key,
        ).pack(side="left", padx=self.sp(5))

        def close_window():
            try:
                window.grab_release()
            except tk.TclError:
                pass
            window.destroy()
            self.api_key_window = None

        ttk.Button(
            button_row,
            text="Cancel",
            style="Clear.TButton",
            command=close_window,
        ).pack(side="left", padx=self.sp(5))

        window.protocol("WM_DELETE_WINDOW", close_window)
        window.grab_set()

    def _handle_robot_busy(self, details=""):
        """Handle a non-interactive ROBOT_BUSY signal."""
        self._robot_busy = True
        self._set_dot(ACCENT_USER, "robot busy")

    def _handle_robot_ready(self, details=""):
        """Handle a non-interactive ROBOT_READY signal."""
        self._robot_busy = False
        if self._brain_online:
            self._set_dot(ACCENT_READY, "ready")

    def _heartbeat_tick(self):
        """Send a heartbeat ping."""
        if not rclpy.ok():
            return

        self._heartbeat_id += 1
        self._heartbeat_pending = True
        self._heartbeat_pending_id = self._heartbeat_id

        self.control_publisher_formatter(
            f"BRAIN_PING:{self._heartbeat_id}"
        )

        self._heartbeat_timeout_job = self.root.after(
            self._heartbeat_timeout_ms,
            self._heartbeat_timed_out
        )


    def _heartbeat_timed_out(self):
        """Brain did not respond. Mark offline and retry."""
        self._heartbeat_timeout_job = None

        if not self._heartbeat_pending:
            return

        self._heartbeat_pending = False
        self._brain_online = False

        self._set_dot(ACCENT_ERROR, "brain offline")

        self.get_logger().warning("Brain is offline. Retrying in 10 seconds.")

        self.root.after(self._heartbeat_interval_ms, self._heartbeat_tick)


    def _handle_brain_pong(self, details=""):
        """Brain responded. Mark online and schedule another check."""

        if not self._heartbeat_pending:
            return

        if details != str(self._heartbeat_pending_id):
            return

        self._heartbeat_pending = False
        self._heartbeat_pending_id = None
        self._brain_online = True

        if self._heartbeat_timeout_job is not None:
            self.root.after_cancel(self._heartbeat_timeout_job)
            self._heartbeat_timeout_job = None

        if self.waiting:
            self._set_dot(ACCENT_SKYE, "thinking…")
        elif self._robot_busy:
            self._set_dot(ACCENT_USER, "robot busy")
        else:
            self._set_dot(ACCENT_READY, "ready")

        self.root.after(self._heartbeat_interval_ms, self._heartbeat_tick)

    # --- ROS callbacks ---

    def toggle_mic(self):
        self.mic_on = not self.mic_on
        msg = Bool()
        msg.data = self.mic_on
        self.mic_pub.publish(msg)
        self.btn_mic.configure(text="\U0001F399 Mic: On" if self.mic_on else "\U0001F399 Mic: Off")

    def voice_callback(self, msg):
        # ears.py heard a "hey skye ..." sentence and already sent it to
        # the brain. Show it in the chat and wait for the reply, exactly
        # like a typed message.
        self.add_message("You", msg.data)
        self.waiting = True
        self.toggle_input("disabled")
        self._set_dot(ACCENT_SKYE, "thinking\u2026")
        self.show_inline_status("Processing request\u2026")

    def send_message(self, event=None):
        if self.entry.instate(["disabled"]):
            return

        text = self._entry_text()
        if not text or self.waiting:
            return

        self.add_message("You", text)

        msg = String()
        msg.data = text
        self.ai_pub.publish(msg)

        self.entry.delete(0, tk.END)

        self.waiting = True
        self.toggle_input("disabled")
        self._set_dot(ACCENT_SKYE, "thinking\u2026")
        self.show_inline_status("Processing request\u2026")

    def status_callback(self, msg):
        if self.waiting:
            self.show_inline_status(msg.data)

    def ai_callback(self, msg):
        if not self.waiting:
            return

        self.waiting = False
        self.toggle_input("normal")
        self.clear_inline_status()
        self._set_dot(ACCENT_READY, "ready")

        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            try:
                data = ast.literal_eval(msg.data)
            except (ValueError, SyntaxError):
                self.get_logger().warn("Received unparseable data on /ai/response")
                self.add_message("Robot", msg.data)
                return

        text = data.get("text", "")
        self.add_message("Robot", text)

        if text:
            subprocess.Popen(["espeak-ng", text])

    def spin_ros(self):
        rclpy.spin_once(self, timeout_sec=0)
        self.root.after(50, self.spin_ros)


def main(args=None):
    rclpy.init(args=args)
    RobotUI()
    rclpy.shutdown()


if __name__ == "__main__":
    main()