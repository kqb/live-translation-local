import { G2Display } from "./g2-display";
import { WsClient } from "./ws-client";

const statusEl = document.getElementById("status");

function setStatus(text: string): void {
  if (statusEl) statusEl.textContent = text;
  console.log(`[main] ${text}`);
}

async function main(): Promise<void> {
  setStatus("Initializing G2 display...");

  const display = new G2Display();
  const ok = await display.init();

  if (!ok) {
    setStatus("G2 SDK not available — running in browser mode");
    console.warn("[main] G2 SDK init failed, will log translations to console");
  }

  setStatus("Connecting to pipeline...");

  const ws = new WsClient();

  ws.onTranslation(async (msg) => {
    setStatus(msg.translated);
    if (ok) {
      await display.updateText(msg.translated);
    }
  });

  ws.start();
  setStatus("Waiting for translations...");
}

main();
