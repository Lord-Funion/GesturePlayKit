# Changelog

## 1.5.0 — Hand occlusion

- Add `show_behind_hand()` for alpha-aware overlays behind an approximate palm and separate finger masks, with adjustable thickness.
- Add synthetic rendering tests and usage documentation.

## 1.4.1 — More tolerant palm-up detection

- Accept gently cupped palms and tolerate one curled finger; widen the default orientation threshold and average four palm knuckles.
- Add `hand.palm_up_score` and configurable `hand.is_palm_up()` for troubleshooting.

## 1.4.0 — Palm-up gesture

- Add `hand.palm_up` to detect open, upward-facing palms using 3-D landmarks, with an example and synthetic orientation tests.

## 1.3.0 — Built-in sound effects

- Add nonblocking `play_sound(...)` for custom WAV files and optional Pygame for cross-platform playback, volume, and overlap.
- Add original generated `play_effect("pop" | "chomp" | "success" | "error")` sounds, usable offline without media downloads.
- Add global sound controls `mute_sounds()`, `unmute_sounds()`, `toggle_sounds()`, `sounds_enabled()`, `set_sounds_enabled()` and `stop_sounds()`.
- Add an audio example and unit tests. Previous tracking and picture functions are unchanged.

## 1.2.0 — Easy overlay visibility

- Add `hide_all_pictures()`, `show_all_pictures()`, `toggle_pictures()`, `pictures_visible()`, and `set_pictures_visible()`.
- All `show_picture()` calls now respect the global visibility flag; hidden overlays don't fetch remote images.
- Add an example and tests for toggling overlays while keeping webcam and text visible.
- No breaking changes to the tracking or rendering API.

## 1.1.0 — Expanded tracking and documentation
- Face: 478 landmark positions, mouth shape, smile and wink approximations, eye closures, two-eye blink transitions, 52 optional MediaPipe blendshape coefficients, optional transformation matrix.
- Hands: estimated handedness, indexed normalized/world coordinates, finger count, pointing and peace sign, palm width and pinch strength, and bounding box.
- Optional full-body pose tracking using MediaPipe Pose Landmarker Lite: 33 landmarks, named joints, angles, arm-raised heuristic, skeleton renderer, visibility.
- `download_models(poses=True)` and CLI `download-models --poses` / `--poses-only`.
- Better beginner tutorials, complete API reference, landmark tables, recipes and troubleshooting.
- Preserved the version 1.0 public imports and default hand + face behavior.

## 1.0.0 — First stable API
- Hand and face tracking, pinches and double-pinches, overlays, helper functions, model download CLI and sample programs.
