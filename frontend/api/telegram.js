// Passes the server's requests on to Telegram, for hosts that cannot connect to it (Hugging Face).
// Set TELEGRAM_BOT_TOKEN here on Vercel, and TELEGRAM_RELAY_URL on the server. The server proves
// itself with a key made from the token, so the token itself is never sent.
import { createHash, timingSafeEqual } from "node:crypto";
import { Buffer } from "node:buffer";
import process from "node:process";

const METHODS = new Set([
  "sendMessage", "sendChatAction", "answerCallbackQuery", "getFile", "getMe", "getWebhookInfo", "setWebhook",
]);
const FILE_PATH = /^[\w-]+(\/[\w-]+(\.\w+)?)+$/;
// Lets the server tell our answers from an ordinary web page
const MARK = { "X-Telegram-Relay": "1", "Cache-Control": "no-store" };

const refuse = (status, description) => Response.json({ ok: false, description }, { status, headers: MARK });

export async function POST(request) {
  const token = (process.env.TELEGRAM_BOT_TOKEN || "").trim();
  if (!token) return refuse(403, "Relay: TELEGRAM_BOT_TOKEN is not set on Vercel");

  const expected = Buffer.from(createHash("sha256").update(`relay:${token}`).digest("hex"));
  const given = Buffer.from(request.headers.get("x-relay-key") || "");
  if (given.length !== expected.length || !timingSafeEqual(given, expected)) {
    return refuse(403, "Relay: the server and Vercel have different bot tokens");
  }

  const { method, payload, file } = await request.json().catch(() => ({}));
  let url;
  if (typeof file === "string" && FILE_PATH.test(file)) url = `https://api.telegram.org/file/bot${token}/${file}`;
  else if (METHODS.has(method)) url = `https://api.telegram.org/bot${token}/${method}`;
  else return refuse(400, "Relay: request not allowed");

  try {
    const answer = await fetch(url, {
      signal: AbortSignal.timeout(12000),
      ...(payload && !file && {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }),
    });
    return new Response(answer.body, {
      status: answer.status,
      headers: { ...MARK, "Content-Type": answer.headers.get("content-type") || "application/octet-stream" },
    });
  } catch (error) {
    // After a timeout the message may have been delivered, so the server must not repeat it
    return error.name === "TimeoutError"
      ? refuse(424, "Relay: Telegram did not answer in time")
      : refuse(502, "Relay: could not connect to Telegram");
  }
}
