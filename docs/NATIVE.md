# Native distribution path (Capacitor)

Prepared up to the submission gate. **No release, TestFlight build, or
Play track has been submitted, and none will be without Aries's word on
that release.** Apple Developer and Google Play licenses are held under
`contact@sunsitevr.com` (Aries, Dec 28 2026: "You can use them
accordingly").

## What exists

- `native/` — Capacitor 9.2.1 wrapper around the exact web build in
  `web/` (room instrument + robotics Ping my room + perception readout,
  one codebase, no fork).
- App name proposal: **Acoustic Twin**.
- Bundle ID / applicationId proposal: **`com.sunsitevr.acoustictwin`**
  (already set in `native/capacitor.config.json`, the Xcode project, and
  the Android Gradle config). Registering that bundle ID under the Apple
  and Google accounts is an account-holder step, below.
- Generated native projects: `native/ios/` (Xcode + Swift Package
  Manager) and `native/android/` (Gradle), synced from `web/` with
  `npx cap sync` (verified locally).
- CI (`.github/workflows/native.yml`): unsigned Android debug APK and
  unsigned iOS simulator build on every push touching `native/` or
  `web/`, no signing credentials required. Artifacts are for inspection,
  not distribution.

## Permissions, declared in plain words

iOS (`native/ios/App/App/Info.plist`):

- `NSMicrophoneUsageDescription` — "Acoustic Twin uses the microphone
  to hear room echoes and measure distances when you tap Ping my room
  or connect the mic. Audio is processed on this device and is not
  uploaded."
- `NSMotionUsageDescription` — "Acoustic Twin uses motion and compass
  heading to track how the phone moves while pinging, so ranges from
  different positions build a map."
- Camera: **not requested** (no `NSCameraUsageDescription`), matching
  the web build's camera-off default.

Android (`native/android/app/src/main/AndroidManifest.xml`):

- `RECORD_AUDIO` — mic echo ranging and array input.
- `MODIFY_AUDIO_SETTINGS` — audio routing/sample-rate control for
  measurement capture.
- `ACTIVITY_RECOGNITION` — step detection for the movement trail.
- `android.hardware.microphone` feature, `required="false"` so the app
  still installs on mic-less devices and degrades honestly.

## Why native matters here (limits it removes)

Safari/iOS web limits this build currently lives under: typically mono
mic grant, resampling, no background sensor access, orientation behind
a permission prompt, and speaker/mic routing controlled by the browser.
The native wrapper unlocks, subject to platform APIs and store review:

- True multi-channel capture where hardware offers it (USB arrays on
  Android; iOS input selection via AVAudioSession), feeding the same
  TDOA bearing estimator that already switches on when ≥2 channels are
  granted.
- Background motion/orientation and, with the right entitlements and
  review justification, background audio sensing for a drone-carried
  phone.
- Deterministic sample rate and processing-off capture instead of
  browser-dependent grants.

None of that is claimed working until a signed build runs on a device;
the web UI's granted-settings readout remains the honesty check inside
the wrapper too.

## Build locally

```bash
cd native
npm install
npx cap sync          # copies ../web into both native projects
npx cap open ios      # Xcode (macOS)
npx cap open android  # Android Studio
```

## Exact account-holder steps to first TestFlight / Play internal build

These need Aries (or the account holder) signed in; no credentials are
stored in this repo and none should be committed.

1. **Apple:** sign in to App Store Connect with the
   `contact@sunsitevr.com` Apple Developer account → register App ID
   `com.sunsitevr.acoustictwin` (or approve a different bundle ID) →
   create the app record "Acoustic Twin". In Xcode, select the team,
   let automatic signing create the certificate/profile, Archive, and
   upload to TestFlight. First upload also needs export-compliance and
   privacy answers (microphone/motion, on-device processing, no data
   collection as built).
2. **Google:** sign in to Play Console with the
   `contact@sunsitevr.com` account → create app "Acoustic Twin",
   package `com.sunsitevr.acoustictwin` → generate an upload keystore
   (keep it out of git; Play App Signing holds the release key) →
   build a signed AAB (`./gradlew bundleRelease` in `native/android`
   with signing config) → upload to the internal testing track and
   complete the data-safety form (microphone, on-device only).
3. **Aries's word** on the specific build before either upload is
   submitted for review or shared with testers.

## Status

Scaffolding, permissions, sync, and unsigned CI: done. Verified
2026-12-28: Native (unsigned) run 52300470579 green end to end —
`android-debug` (1m41s, unsigned debug APK artifact) and
`ios-unsigned` (1m34s, unsigned iOS Simulator build,
`CODE_SIGNING_ALLOWED=NO`). That is compile proof only; no signed
build, device run, or store submission. Signed builds,
store records, TestFlight, and Play tracks: **not started**, gated on
the steps above. Real-device mic/array behavior in the wrapper is
UNVERIFIED until a signed build runs on Aries's iPhone.
