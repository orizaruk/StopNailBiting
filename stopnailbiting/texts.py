"""User-facing texts in English and German."""

import ctypes
import locale
import sys

ENGLISH = {
    "lang": "en",
    "weekdays": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    "yesterday": "yesterday",
    "on_weekday": "on {weekday}",
    # Streak
    "streak_caption": "without biting your nails",
    "streak_note": "Only time in front of the camera counts.",
    "record": "Best so far: {duration}",
    "streak_start": "Fresh start. First goal: {goal}.",
    "streak_30": "Good start! {left} to go until {goal}.",
    "streak_60": "A whole hour, well done! {left} to go until {goal}.",
    "streak_120": "Two hours, that takes real willpower. {left} to go until {goal}.",
    "streak_240": "Four hours! You can be proud of that. {left} to go until {goal}.",
    "streak_480": "Eight hours. You reached every goal. Outstanding!",
    "streak_near_record": "Strong! {left} to go until your record.",
    "streak_record": "New record! You have never gone this long before.",
    # Comparison with an earlier day
    "better": "{percent}% less nail biting today than {reference}",
    "worse": "More than {reference} today. The day is not over yet.",
    "same": "About as much as {reference} today",
    "clean": "Not a single time today ({reference}: {count})",
    "both_clean": "Not a single time today, just like {reference}",
    "too_early": "Today's comparison starts after one hour in front of the camera.",
    "no_reference": "From your second day on, you will see here whether it is getting less.",
    # Patterns
    "week_better": "{percent}% less in the last 7 days than in the 7 days before",
    "falling_days": "{days} days in a row, each better than the one before",
    "clean_day": "Your last full day was completely bite-free",
    "clean_days": "{days} full days in a row without biting your nails",
    "hardest": "The hardest time for you is between {start}:00 and {end}:00",
    # Chart
    "chart_title": "Times per hour in front of the camera",
    "range_7": "7 days",
    "range_30": "30 days",
    "today": "Today",
    "day_detail": "{count}× in {duration}",
    "day_short": "{count}× in {duration}, too short to compare",
    "day_empty": "Not tracked",
    # Recent alerts
    "recent_title": "Recent alerts",
    "recent_empty": "No alerts yet. Each one will be listed here.",
    "dismiss": "False alarm",
    "dismissed": "Not counted",
    "undo": "Undo",
    # Notifications
    "praise_milestone": "{duration} without biting your nails. Well done!",
    "praise_record": "New record! You beat your previous best of {duration}.",
    "praise_clean_day": "Your last full day was completely bite-free. Impressive!",
    "praise_clean_days": "{days} full days in a row without biting your nails. Impressive!",
    # Tray menu and alert
    "menu_dashboard": "Dashboard",
    "menu_statistics": "Statistics",
    "menu_tracking": "Track Statistics",
    "menu_praise": "Praise Notifications",
    "menu_camera": "Choose Camera",
    "menu_camera_refresh": "Refresh Cameras",
    "menu_camera_auto": "Auto / Default",
    "menu_camera_none": "No cameras found",
    "menu_alerts": "Alert Settings",
    "menu_flash": "Enable Flash",
    "menu_sound": "Enable Sound",
    "menu_pause_media": "Pause Media on Alert",
    "menu_drinking": "Drinking Detection",
    "menu_volume": "Volume",
    "menu_autostart": "Start with Windows",
    "menu_pause_for": "Pause for...",
    "menu_30_minutes": "30 minutes",
    "menu_1_hour": "1 hour",
    "menu_2_hours": "2 hours",
    "menu_pause": "Pause",
    "menu_resume": "Resume",
    "menu_resume_remaining": "Resume ({duration} remaining)",
    "menu_quit": "Quit",
    "status_monitoring": "Monitoring",
    "status_paused": "Paused",
    "status_no_camera": "No camera",
    "alert": "⚠️ STOP NAIL BITING ⚠️",
}

GERMAN = {
    "lang": "de",
    "weekdays": ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"],
    "yesterday": "gestern",
    "on_weekday": "am {weekday}",
    "streak_caption": "ohne Nägelkauen",
    "streak_note": "Es zählt nur die Zeit vor der Kamera.",
    "record": "Rekord: {duration}",
    "streak_start": "Neuer Anlauf. Erstes Ziel: {goal}.",
    "streak_30": "Guter Start! Noch {left} bis {goal}.",
    "streak_60": "Eine ganze Stunde, gut gemacht! Noch {left} bis {goal}.",
    "streak_120": "Zwei Stunden, das braucht echte Willenskraft. Noch {left} bis {goal}.",
    "streak_240": "Vier Stunden! Darauf kannst du stolz sein. Noch {left} bis {goal}.",
    "streak_480": "Acht Stunden. Du hast alle Etappen geschafft. Hervorragend!",
    "streak_near_record": "Stark! Noch {left} bis zu deinem Rekord.",
    "streak_record": "Neuer Rekord! So lange hast du noch nie durchgehalten.",
    "better": "Heute {percent} % weniger gekaut als {reference}",
    "worse": "Heute mehr als {reference}. Der Tag ist noch nicht vorbei.",
    "same": "Heute etwa so viel wie {reference}",
    "clean": "Heute noch kein einziges Mal gekaut ({reference}: {count})",
    "both_clean": "Heute kein einziges Mal gekaut, genau wie {reference}",
    "too_early": "Der heutige Vergleich beginnt nach einer Stunde vor der Kamera.",
    "no_reference": "Ab dem zweiten Tag siehst du hier, ob es weniger wird.",
    "week_better": "{percent} % weniger in den letzten 7 Tagen als in den 7 Tagen davor",
    "falling_days": "{days} Tage in Folge, jeder besser als der davor",
    "clean_day": "Dein letzter ganzer Tag war komplett ohne Nägelkauen",
    "clean_days": "{days} ganze Tage in Folge ohne Nägelkauen",
    "hardest": "Am schwierigsten ist es für dich zwischen {start} und {end} Uhr",
    "chart_title": "Wie oft pro Stunde vor der Kamera",
    "range_7": "7 Tage",
    "range_30": "30 Tage",
    "today": "Heute",
    "day_detail": "{count}× in {duration}",
    "day_short": "{count}× in {duration}, zu kurz zum Vergleichen",
    "day_empty": "Nicht erfasst",
    "recent_title": "Letzte Alarme",
    "recent_empty": "Noch keine Alarme. Hier wird jeder einzelne aufgelistet.",
    "dismiss": "Fehlalarm",
    "dismissed": "Zählt nicht",
    "undo": "Rückgängig",
    "praise_milestone": "{duration} ohne Nägelkauen. Gut gemacht!",
    "praise_record": "Neuer Rekord! Du hast deine Bestzeit von {duration} übertroffen.",
    "praise_clean_day": "Dein letzter ganzer Tag war komplett ohne Nägelkauen. Beeindruckend!",
    "praise_clean_days": "{days} ganze Tage in Folge ohne Nägelkauen. Beeindruckend!",
    "menu_dashboard": "Dashboard",
    "menu_statistics": "Statistik",
    "menu_tracking": "Statistik aufzeichnen",
    "menu_praise": "Lob als Benachrichtigung",
    "menu_camera": "Kamera wählen",
    "menu_camera_refresh": "Kameras neu suchen",
    "menu_camera_auto": "Automatisch",
    "menu_camera_none": "Keine Kamera gefunden",
    "menu_alerts": "Alarm-Einstellungen",
    "menu_flash": "Rote Warnung",
    "menu_sound": "Warnton",
    "menu_pause_media": "Medien bei Alarm pausieren",
    "menu_drinking": "Trinken erkennen",
    "menu_volume": "Lautstärke",
    "menu_autostart": "Mit Windows starten",
    "menu_pause_for": "Pause für...",
    "menu_30_minutes": "30 Minuten",
    "menu_1_hour": "1 Stunde",
    "menu_2_hours": "2 Stunden",
    "menu_pause": "Pausieren",
    "menu_resume": "Fortsetzen",
    "menu_resume_remaining": "Fortsetzen (noch {duration})",
    "menu_quit": "Beenden",
    "status_monitoring": "Aktiv",
    "status_paused": "Pausiert",
    "status_no_camera": "Keine Kamera",
    "alert": "⚠️ FINGER WEG VOM MUND ⚠️",
}


def load_texts():
    """Return the texts in the Windows display language, English by default."""
    if sys.platform == "win32":
        language_id = ctypes.windll.kernel32.GetUserDefaultUILanguage()
        language = locale.windows_locale.get(language_id, "")
    else:
        language = locale.getlocale()[0] or ""
    return GERMAN if language.startswith("de") else ENGLISH


def format_duration(seconds):
    """Format seconds as e.g. '45 s', '12 min', '2 h', or '2 h 5 min'."""
    if seconds < 60:
        text = f"{int(seconds)} s"
    else:
        hours, minutes = divmod(int(seconds) // 60, 60)
        parts = [f"{hours} h"] if hours else []
        if minutes:
            parts.append(f"{minutes} min")
        text = " ".join(parts)
    return text.replace(" ", "\u00a0")  # Keep the duration on one line


def praise_message(texts, praise):
    """Return the notification text for newly earned praise."""
    if praise.kind == "clean_day":
        key = "praise_clean_day" if praise.value == 1 else "praise_clean_days"
        return texts[key].format(days=praise.value)
    return texts[f"praise_{praise.kind}"].format(
        duration=format_duration(praise.value)
    )
