"""System tray icon, menu, app state, and Windows startup integration."""

import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta

import pystray
from PIL import Image, ImageDraw

from .dashboard import WINDOW_TITLE
from .launcher import DASHBOARD_FLAG
from .platform_windows import close_window, double_click_seconds, focus_window
from .resources import resource_path
from .texts import load_texts, praise_message


class AppController:
    """Controls app state and system tray integration."""

    def __init__(self, config, sound_manager, camera_manager):
        """Initialize app controller with config and integration managers."""
        self.config = config
        self.texts = load_texts()
        self.sound_manager = sound_manager
        self.camera_manager = camera_manager
        self.running = True
        self.paused = False
        self.pause_until = None
        self.pause_timer = None
        self.icon = None
        self.icon_active = self._create_icon_image(active=True)
        self.icon_paused = self._create_icon_image(active=False)
        self.camera_unavailable = False
        self.camera_choices = self.camera_manager.list_camera_choices()
        self.active_camera_selection = self.config.get("camera_name")
        self._pending_camera_switch = None
        self._has_pending_camera_switch = False
        self._camera_switch_lock = threading.Lock()
        self._dashboard_process = None
        self._last_tray_click = 0.0

    def _create_icon_image(self, active=True):
        """Create a 64x64 tray icon image."""
        size = 64
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        fill_color = (220, 53, 69) if active else (128, 128, 128)
        margin = 4
        draw.ellipse(
            [margin, margin, size - margin, size - margin],
            fill=fill_color,
            outline=(255, 255, 255),
            width=2,
        )
        center = size // 2
        draw.rectangle(
            [center - 8, center - 12, center + 8, center + 12],
            fill=(255, 255, 255),
        )
        return img

    def _current_status_text(self):
        if self.paused:
            return self.texts["status_paused"]
        if self.camera_unavailable:
            return self.texts["status_no_camera"]
        return self.texts["status_monitoring"]

    def _update_icon_and_title(self):
        if not self.icon:
            return

        status = self._current_status_text()
        is_paused_visual = self.paused or self.camera_unavailable
        self.icon.icon = self.icon_paused if is_paused_visual else self.icon_active
        camera_label = self.camera_manager.selection_to_label(
            self.active_camera_selection
        )
        self.icon.title = f"Stop Nail Biting - {status} ({camera_label})"

    def _update_menu(self):
        if not self.icon:
            return
        self.icon.menu = self._build_main_menu()
        try:
            self.icon.update_menu()
        except Exception:
            pass

    def set_camera_unavailable(self, unavailable):
        self.camera_unavailable = unavailable
        self._update_icon_and_title()
        self._update_menu()

    def set_active_camera(self, selection):
        self.active_camera_selection = selection
        self._update_icon_and_title()
        self._update_menu()

    def refresh_camera_choices(self, icon=None, item=None):
        self.camera_choices = self.camera_manager.list_camera_choices()
        print(f"[Tray] Cameras refreshed ({len(self.camera_choices)} found)")
        self._update_menu()

    def request_camera_switch(self, selection):
        with self._camera_switch_lock:
            self._pending_camera_switch = selection
            self._has_pending_camera_switch = True
        self.config.set("camera_name", selection)
        print(
            f"[Tray] Camera switch requested: {self.camera_manager.selection_to_log_label(selection)}"
        )

    def consume_camera_switch_request(self):
        with self._camera_switch_lock:
            if not self._has_pending_camera_switch:
                return False, None
            selection = self._pending_camera_switch
            self._pending_camera_switch = None
            self._has_pending_camera_switch = False
        return True, selection

    def toggle_pause(self, icon, item):
        """Toggle pause state and update icon."""
        if self.paused:
            self._cancel_timed_pause()
        self.paused = not self.paused
        status = "Paused" if self.paused else "Monitoring"
        print(f"[Tray] {status}")
        self._update_icon_and_title()

    def pause_for_interval(self, minutes):
        """Pause detection for a specific duration."""
        self._cancel_timed_pause()
        self.paused = True
        self.pause_until = datetime.now() + timedelta(minutes=minutes)
        self.pause_timer = threading.Timer(minutes * 60, self._resume_from_timer)
        self.pause_timer.daemon = True
        self.pause_timer.start()
        print(
            f"[Tray] Paused for {minutes} minutes (until {self.pause_until.strftime('%H:%M')})"
        )
        self._update_icon_and_title()

    def _resume_from_timer(self):
        """Called when timed pause expires to resume detection."""
        self.paused = False
        self.pause_until = None
        self.pause_timer = None
        print("[Tray] Timed pause expired - Monitoring")
        self._update_icon_and_title()

    def _cancel_timed_pause(self):
        """Cancel any active timed pause timer."""
        if self.pause_timer is not None:
            self.pause_timer.cancel()
            self.pause_timer = None
        self.pause_until = None

    def quit_app(self, icon, item):
        """Signal the app to quit."""
        print("[Tray] Quit requested")
        self._cancel_timed_pause()
        self.running = False
        if self.icon:
            self.icon.stop()

    def get_pause_text(self, item):
        """Dynamic menu item text for pause/resume."""
        if not self.paused:
            return self.texts["menu_pause"]

        if self.pause_until is not None:
            remaining = self.pause_until - datetime.now()
            if remaining.total_seconds() > 0:
                total_minutes = int(remaining.total_seconds() / 60)
                hours = total_minutes // 60
                minutes = total_minutes % 60
                duration = f"{hours}h {minutes}m" if hours > 0 else f"{minutes}m"
                return self.texts["menu_resume_remaining"].format(duration=duration)

        return self.texts["menu_resume"]

    def is_flash_enabled(self, item):
        return self.config.get("flash_enabled")

    def is_sound_enabled(self, item):
        return self.config.get("sound_enabled")

    def toggle_flash(self, icon, item):
        new_value = not self.config.get("flash_enabled")
        self.config.set("flash_enabled", new_value)
        print(f"[Tray] Flash {'enabled' if new_value else 'disabled'}")

    def toggle_sound(self, icon, item):
        new_value = not self.config.get("sound_enabled")
        self.config.set("sound_enabled", new_value)
        if not new_value:
            self.sound_manager.stop_sound()
        print(f"[Tray] Sound {'enabled' if new_value else 'disabled'}")

    def is_drinking_detection_enabled(self, item):
        return self.config.get("drinking_detection_enabled")

    def toggle_drinking_detection(self, icon, item):
        new_value = not self.config.get("drinking_detection_enabled")
        self.config.set("drinking_detection_enabled", new_value)
        print(f"[Tray] Drinking detection {'enabled' if new_value else 'disabled'}")

    def is_pause_media_enabled(self, item):
        return self.config.get("pause_media_on_alert")

    def toggle_pause_media(self, icon, item):
        new_value = not self.config.get("pause_media_on_alert")
        self.config.set("pause_media_on_alert", new_value)
        print(f"[Tray] Pause media on alert {'enabled' if new_value else 'disabled'}")

    def is_tracking_enabled(self, item):
        return self.config.get("tracking_enabled")

    def toggle_tracking(self, icon, item):
        """Turn statistics, praise, and the dashboard on or off altogether."""
        new_value = not self.config.get("tracking_enabled")
        self.config.set("tracking_enabled", new_value)
        if not new_value:
            self.close_dashboard()
        print(f"[Tray] Statistics {'enabled' if new_value else 'disabled'}")

    def is_praise_enabled(self, item):
        return self.config.get("praise_enabled")

    def toggle_praise(self, icon, item):
        new_value = not self.config.get("praise_enabled")
        self.config.set("praise_enabled", new_value)
        print(f"[Tray] Praise notifications {'enabled' if new_value else 'disabled'}")

    def show_praise(self, praise):
        """Show newly earned praise as a Windows notification."""
        if not self.icon or not self.config.get("praise_enabled"):
            return
        try:
            self.icon.notify(praise_message(self.texts, praise), "Stop Nail Biting")
        except Exception as e:
            print(f"[Tray] Failed to show praise: {e}")

    def handle_tray_click(self, icon, item):
        """Open the dashboard on double-click; pystray only reports single clicks."""
        now = time.monotonic()
        if now - self._last_tray_click <= double_click_seconds():
            self._last_tray_click = 0.0
            self.open_dashboard()
        else:
            self._last_tray_click = now

    def open_dashboard(self, icon=None, item=None):
        """Open the dashboard window, or bring it to the front if it is open."""
        if not self.config.get("tracking_enabled"):
            return
        if self._dashboard_process and self._dashboard_process.poll() is None:
            focus_window(WINDOW_TITLE)
            return

        command = [sys.executable]
        if not getattr(sys, "frozen", False):
            command.append(resource_path("main.py"))
        try:
            self._dashboard_process = subprocess.Popen([*command, DASHBOARD_FLAG])
        except Exception as e:
            print(f"[Tray] Failed to open dashboard: {e}")

    def close_dashboard(self):
        """Close the dashboard window when the app exits."""
        if self._dashboard_process and self._dashboard_process.poll() is None:
            close_window(WINDOW_TITLE)
            try:
                self._dashboard_process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._dashboard_process.kill()

    def is_start_with_windows(self, item):
        return self.config.get("start_with_windows")

    def toggle_start_with_windows(self, icon, item):
        new_value = not self.config.get("start_with_windows")
        if new_value:
            success = self._create_startup_shortcut()
        else:
            success = self._remove_startup_shortcut()
        if success:
            self.config.set("start_with_windows", new_value)
            print(f"[Tray] Start with Windows {'enabled' if new_value else 'disabled'}")
        else:
            print("[Tray] Failed to update startup setting")

    def _get_startup_folder(self):
        if sys.platform != "win32":
            return None
        return os.path.join(
            os.environ.get("APPDATA", ""),
            "Microsoft",
            "Windows",
            "Start Menu",
            "Programs",
            "Startup",
        )

    def _get_shortcut_path(self):
        startup_folder = self._get_startup_folder()
        if startup_folder:
            return os.path.join(startup_folder, "StopNailBiting.lnk")
        return None

    def _get_exe_path(self):
        if getattr(sys, "frozen", False):
            return sys.executable
        return f'"{sys.executable}" "{os.path.abspath(__file__)}"'

    def _create_startup_shortcut(self):
        if sys.platform != "win32":
            print("[Startup] Not on Windows, skipping")
            return False

        shortcut_path = self._get_shortcut_path()
        exe_path = self._get_exe_path()
        if not shortcut_path:
            return False

        try:
            ps_script = f'''
$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut("{shortcut_path}")
$Shortcut.TargetPath = "{exe_path}"
$Shortcut.WorkingDirectory = "{os.path.dirname(exe_path)}"
$Shortcut.Description = "Stop Nail Biting Detection"
$Shortcut.Save()
'''
            subprocess.run(
                ["powershell", "-Command", ps_script], capture_output=True, check=True
            )
            print(f"[Startup] Created shortcut at {shortcut_path}")
            return True
        except Exception as e:
            print(f"[Startup] Failed to create shortcut: {e}")
            return False

    def _remove_startup_shortcut(self):
        shortcut_path = self._get_shortcut_path()
        if not shortcut_path:
            return False

        try:
            if os.path.exists(shortcut_path):
                os.remove(shortcut_path)
                print(f"[Startup] Removed shortcut from {shortcut_path}")
            return True
        except Exception as e:
            print(f"[Startup] Failed to remove shortcut: {e}")
            return False

    def _volume_menu_item(self, label, level):
        def is_checked(item):
            return abs(self.config.get("volume") - level) < 0.01

        def set_level(icon, item):
            self.config.set("volume", level)
            self.sound_manager.set_volume(level)

        return pystray.MenuItem(label, set_level, checked=is_checked)

    def _camera_menu_item(self, selection, label):
        def set_camera(icon, item):
            self.request_camera_switch(selection)

        def is_selected(item):
            return self.active_camera_selection == selection

        return pystray.MenuItem(label, set_camera, checked=is_selected)

    def _build_camera_menu(self):
        items = [
            pystray.MenuItem(self.texts["menu_camera_refresh"], self.refresh_camera_choices),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                self.texts["menu_camera_auto"],
                lambda icon, item: self.request_camera_switch(None),
                checked=lambda item: self.active_camera_selection is None,
            ),
        ]

        if self.camera_choices:
            for selection, label in self.camera_choices:
                items.append(self._camera_menu_item(selection, label))
        else:
            items.append(
                pystray.MenuItem(
                    self.texts["menu_camera_none"],
                    lambda icon, item: None,
                    enabled=False,
                )
            )
        return pystray.Menu(*items)

    def _build_main_menu(self):
        volume_menu = pystray.Menu(
            self._volume_menu_item("100%", 1.0),
            self._volume_menu_item("75%", 0.75),
            self._volume_menu_item("50%", 0.50),
            self._volume_menu_item("25%", 0.25),
        )

        pause_interval_menu = pystray.Menu(
            pystray.MenuItem(
                self.texts["menu_30_minutes"],
                lambda icon, item: self.pause_for_interval(30),
            ),
            pystray.MenuItem(
                self.texts["menu_1_hour"],
                lambda icon, item: self.pause_for_interval(60),
            ),
            pystray.MenuItem(
                self.texts["menu_2_hours"],
                lambda icon, item: self.pause_for_interval(120),
            ),
        )

        alert_settings_menu = pystray.Menu(
            pystray.MenuItem(
                self.texts["menu_flash"],
                self.toggle_flash,
                checked=self.is_flash_enabled,
            ),
            pystray.MenuItem(
                self.texts["menu_sound"],
                self.toggle_sound,
                checked=self.is_sound_enabled,
            ),
            pystray.MenuItem(
                self.texts["menu_pause_media"],
                self.toggle_pause_media,
                checked=self.is_pause_media_enabled,
            ),
            pystray.MenuItem(
                self.texts["menu_drinking"],
                self.toggle_drinking_detection,
                checked=self.is_drinking_detection_enabled,
            ),
        )

        statistics_menu = pystray.Menu(
            pystray.MenuItem(
                self.texts["menu_tracking"],
                self.toggle_tracking,
                checked=self.is_tracking_enabled,
            ),
            pystray.MenuItem(
                self.texts["menu_praise"],
                self.toggle_praise,
                checked=self.is_praise_enabled,
                enabled=self.is_tracking_enabled,
            ),
        )

        return pystray.Menu(
            # Hidden: receives clicks on the tray icon itself
            pystray.MenuItem(
                "Tray click", self.handle_tray_click, default=True, visible=False
            ),
            pystray.MenuItem(
                self.texts["menu_dashboard"],
                self.open_dashboard,
                enabled=self.is_tracking_enabled,
            ),
            pystray.MenuItem(self.texts["menu_statistics"], statistics_menu),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(self.texts["menu_camera"], self._build_camera_menu()),
            pystray.MenuItem(self.texts["menu_alerts"], alert_settings_menu),
            pystray.MenuItem(self.texts["menu_volume"], volume_menu),
            pystray.MenuItem(
                self.texts["menu_autostart"],
                self.toggle_start_with_windows,
                checked=self.is_start_with_windows,
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(self.texts["menu_pause_for"], pause_interval_menu),
            pystray.MenuItem(
                self.get_pause_text,
                self.toggle_pause,
            ),
            pystray.MenuItem(self.texts["menu_quit"], self.quit_app),
        )

    def setup_tray(self):
        """Create and configure the system tray icon with menu."""
        self.icon = pystray.Icon(
            "StopNailBiting",
            self.icon_active,
            f"Stop Nail Biting - {self.texts['status_monitoring']}",
            self._build_main_menu(),
        )
        self._update_icon_and_title()
        return self.icon

    def run_tray(self):
        """Run the tray icon (call from a separate thread)."""
        icon = self.setup_tray()
        icon.run()
