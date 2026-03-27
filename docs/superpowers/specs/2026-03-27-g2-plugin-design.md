# G2 Plugin: Sideloaded Even Hub SDK App for Live Translation

**Date:** 2026-03-27
**Status:** Draft
**Scope:** New `g2-plugin/` directory — standalone Vite/TypeScript project

## Problem

The current G2 output (`src/g2_output.py`) uses raw BLE packets with a reverse-engineered protocol — 730 lines of byte manipulation, CRC tables, and fragile auth handshakes. The Even Hub SDK now provides an official, supported way to build apps that run on G2 glasses via sideloading (WebView). This replaces the BLE approach with a clean, maintainable web app.

## Solution

A Vite/TypeScript web app that:

1. Runs on G2 glasses as a sideloaded app (loaded via QR code in the Even App)
2. Connects to the existing pipeline WebSocket (port 8765)
3. Filters for `ja_to_en` direction messages only
4. Displays the latest English translation using the Even Hub SDK's `textContainerUpgrade` API

No changes to the Python pipeline are required.

## Architecture

```
Python Pipeline          WebSocket :8765         G2 Plugin (Vite :5173)       G2 Glasses
┌──────────────┐        ┌───────────────┐       ┌──────────────────────┐     ┌──────────┐
│ Whisper       │        │ directional_  │       │ ws-client.ts         │     │ Even Hub │
│ + NLLB-200   │───────▶│ subtitle      │──────▶│ (filter ja_to_en)    │────▶│ SDK      │
│ JA→EN        │        │ ja_to_en      │       │                      │     │ text     │
└──────────────┘        └───────────────┘       │ g2-display.ts        │     │ container│
                                                │ (textContainerUpgrade)│     └──────────┘
                                                └──────────────────────┘
```

**Display separation:**

- G2 glasses: JA→EN translations only
- Web overlay (existing, port 8766): EN→JA translations only
- Pipeline broadcasts both directions — each consumer filters for what it needs

## WebSocket Message Format (Existing)

The pipeline already sends this on port 8765:

```json
{
  "type": "directional_subtitle",
  "direction": "ja_to_en",
  "history": [
    {
      "original": "こんにちは",
      "translated": "Hello",
      "timestamp": 1706000101.23
    }
  ]
}
```

The G2 plugin only cares about messages where `direction === "ja_to_en"`. It takes the last entry in `history` and displays `translated` on the glasses.

## Even Hub SDK Integration

### Startup Sequence

1. SDK bridge initializes (provided by the Even App WebView environment)
2. Call `createStartUpPageContainer` with a single text container
3. Wait for WebSocket connection to pipeline
4. On each `ja_to_en` message, call `textContainerUpgrade` to update the text

### Container Setup

```typescript
await bridge.createStartUpPageContainer(
  new CreateStartUpPageContainer({
    containerTotalNum: 1,
    textObject: [
      new TextContainer({
        containerID: 1,
        containerName: "translation",
        contentOffset: 0,
        contentLength: 200,
        content: "Waiting for translation...",
      }),
    ],
  })
);
```

### Text Updates

```typescript
await bridge.textContainerUpgrade(
  new TextContainerUpgrade({
    containerID: 1,
    containerName: "translation",
    contentOffset: 0,
    contentLength: text.length,
    content: text,
  })
);
```

This is flicker-free — no full page rebuild needed per update.

## WebSocket Client

- Auto-derives URL: `ws://${window.location.hostname}:8765`
- Reconnects on disconnect with exponential backoff (1s, 2s, 4s, max 10s)
- Filters messages: only processes `type === "directional_subtitle"` where `direction === "ja_to_en"`
- Extracts last entry from `history` array, passes `translated` string to display module

## File Structure

```
g2-plugin/
├── package.json          # Dependencies: @evenrealities/even_hub_sdk, vite, typescript
├── tsconfig.json         # TypeScript config
├── vite.config.ts        # Vite config (host: true for LAN access)
├── index.html            # Entry HTML (minimal shell)
└── src/
    ├── main.ts           # Entry: init SDK bridge, start WS client, wire together
    ├── ws-client.ts      # WebSocket connection, reconnect, message filtering
    └── g2-display.ts     # Even Hub SDK wrapper: container setup + text updates
```

## Module Responsibilities

### `main.ts`

- Initializes the Even Hub SDK bridge
- Creates the text container layout via `g2-display.ts`
- Starts the WebSocket client via `ws-client.ts`
- Wires WS messages to display updates

### `ws-client.ts`

- Manages WebSocket lifecycle (connect, reconnect, close)
- Parses incoming JSON messages
- Filters for `ja_to_en` directional subtitles
- Exposes a callback for new translations: `onTranslation(text: string)`
- Reconnect with exponential backoff (1s → 2s → 4s → max 10s)

### `g2-display.ts`

- Wraps Even Hub SDK calls
- `initDisplay()`: calls `createStartUpPageContainer` with one text container
- `updateText(text: string)`: calls `textContainerUpgrade` to replace displayed text
- Handles SDK errors gracefully (log and continue)

## Vite Configuration

```typescript
export default defineConfig({
  server: {
    host: true, // Listen on 0.0.0.0 so glasses can reach it on LAN
  },
});
```

The `host: true` setting is critical — the G2 WebView needs to reach the dev server via LAN IP, not localhost.

## Development Workflow

1. Start the Python pipeline: `live-translator run`
2. Start the Vite dev server: `cd g2-plugin && npm run dev`
3. Open the Even App on your phone
4. Sideload → scan QR code pointing to `http://<local-ip>:5173`
5. App loads on glasses, connects to pipeline WebSocket, displays translations

For iteration: Vite HMR updates the app in the WebView automatically (if the WebView supports it). Otherwise, re-scan the QR code.

## Deployment (Future)

For persistence without re-scanning:

1. Deploy to a public URL (Vercel, Cloudflare Pages)
2. Add the URL as a bookmark/favorite in the Even App (if supported)
3. Or wait for the Even Hub store portal to go live and publish there

The Vite app builds to static files (`npm run build` → `dist/`), deployable anywhere.

## What This Does NOT Change

- No modifications to `src/pipeline.py` or `src/obs_output.py`
- No modifications to the existing WebSocket server or message format
- The existing BLE-based `src/g2_output.py` remains available as a fallback
- The OBS web overlay continues to work independently

## Error Handling

- **WebSocket disconnected:** Show "Connecting..." on glasses, auto-reconnect
- **SDK not available:** Log error to console (app loaded outside Even App WebView)
- **Empty translation:** Skip update, keep previous text displayed
- **SDK call failure:** Log and continue — don't crash the app
