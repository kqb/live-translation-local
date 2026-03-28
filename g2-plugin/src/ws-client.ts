export interface TranslationMessage {
  original: string;
  translated: string;
  timestamp: number;
}

interface DirectionalSubtitle {
  type: "directional_subtitle";
  direction: string;
  history: TranslationMessage[];
}

type TranslationCallback = (message: TranslationMessage) => void;

export class WsClient {
  private ws: WebSocket | null = null;
  private callback: TranslationCallback | null = null;
  private reconnectDelay = 1000;
  private maxReconnectDelay = 10000;
  private shouldConnect = false;
  private readonly url: string;

  constructor() {
    const host = window.location.hostname || "localhost";
    this.url = `ws://${host}:8765`;
  }

  onTranslation(callback: TranslationCallback): void {
    this.callback = callback;
  }

  start(): void {
    this.shouldConnect = true;
    this.connect();
  }

  stop(): void {
    this.shouldConnect = false;
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
  }

  private connect(): void {
    if (!this.shouldConnect) return;

    console.log(`[ws] Connecting to ${this.url}`);
    this.ws = new WebSocket(this.url);

    this.ws.onopen = () => {
      console.log("[ws] Connected");
      this.reconnectDelay = 1000;
    };

    this.ws.onmessage = (event: MessageEvent) => {
      this.handleMessage(event.data as string);
    };

    this.ws.onclose = () => {
      console.log("[ws] Disconnected");
      this.ws = null;
      this.scheduleReconnect();
    };

    this.ws.onerror = () => {
      this.ws?.close();
    };
  }

  private handleMessage(data: string): void {
    let parsed: DirectionalSubtitle;
    try {
      parsed = JSON.parse(data) as DirectionalSubtitle;
    } catch {
      return;
    }

    if (parsed.type !== "directional_subtitle") return;
    // TODO: restore "ja_to_en" filter after testing
    // if (parsed.direction !== "ja_to_en") return;
    if (!parsed.history || parsed.history.length === 0) return;

    const latest = parsed.history[parsed.history.length - 1];
    if (!latest?.translated) return;

    this.callback?.(latest);
  }

  private scheduleReconnect(): void {
    if (!this.shouldConnect) return;

    console.log(`[ws] Reconnecting in ${this.reconnectDelay}ms`);
    setTimeout(() => this.connect(), this.reconnectDelay);
    this.reconnectDelay = Math.min(
      this.reconnectDelay * 2,
      this.maxReconnectDelay
    );
  }
}
