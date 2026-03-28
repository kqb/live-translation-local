import {
  waitForEvenAppBridge,
  CreateStartUpPageContainer,
  TextContainerProperty,
  TextContainerUpgrade,
  StartUpPageCreateResult,
  type EvenAppBridge,
} from "@evenrealities/even_hub_sdk";

const CONTAINER_ID = 1;
const CONTAINER_NAME = "translation";

export class G2Display {
  private bridge: EvenAppBridge | null = null;
  private initialized = false;

  async init(): Promise<boolean> {
    try {
      const timeout = new Promise<never>((_, reject) =>
        setTimeout(() => reject(new Error("Bridge timeout")), 2000)
      );
      this.bridge = await Promise.race([waitForEvenAppBridge(), timeout]);
      console.log("[g2] Bridge ready");
    } catch (e) {
      console.warn("[g2] Bridge not available (expected outside Even App):", e);
      return false;
    }

    const textContainer = new TextContainerProperty({
      xPosition: 0,
      yPosition: 0,
      width: 576,
      height: 288,
      containerID: CONTAINER_ID,
      containerName: CONTAINER_NAME,
      content: "Waiting for translation...",
    });

    try {
      const result = await this.bridge.createStartUpPageContainer(
        new CreateStartUpPageContainer({
          containerTotalNum: 1,
          textObject: [textContainer],
        })
      );

      if (result === StartUpPageCreateResult.success) {
        this.initialized = true;
        console.log("[g2] Display initialized");
        return true;
      }

      console.error("[g2] createStartUpPageContainer failed:", result);
      return false;
    } catch (e) {
      console.error("[g2] Display init error:", e);
      return false;
    }
  }

  async updateText(text: string): Promise<void> {
    if (!this.bridge || !this.initialized) return;

    try {
      await this.bridge.textContainerUpgrade(
        new TextContainerUpgrade({
          containerID: CONTAINER_ID,
          containerName: CONTAINER_NAME,
          contentOffset: 0,
          contentLength: text.length,
          content: text,
        })
      );
    } catch (e) {
      console.error("[g2] Text update error:", e);
    }
  }
}
