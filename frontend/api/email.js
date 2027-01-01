// Sends the server's emails through Gmail, for hosts that block mail ports (Hugging Face).
// Set SMTP_USER and SMTP_PASS (a Gmail app password) here on Vercel, the same as on the server.
// The server proves itself with a key made from the password, so the password is never sent.
import { createHash, timingSafeEqual } from "node:crypto";
import { Buffer } from "node:buffer";
import process from "node:process";
import nodemailer from "nodemailer";

const ONE_ADDRESS = /^[^\s@<>,;:"]+@[^\s@<>,;:"]+\.[^\s@<>,;:"]+$/;
// Lets the server tell our answers from an ordinary web page
const answer = (status, detail) => Response.json({ detail }, { status, headers: { "X-Email-Relay": "1", "Cache-Control": "no-store" } });

export async function POST(request) {
  const user = (process.env.SMTP_USER || "").trim();
  const pass = (process.env.SMTP_PASS || "").replace(/\s/g, ""); // Google shows it in groups of four
  if (!user || !pass) return answer(403, "SMTP_USER and SMTP_PASS are not set on Vercel");

  const expected = Buffer.from(createHash("sha256").update(`email:${pass}`).digest("hex"));
  const given = Buffer.from(request.headers.get("x-relay-key") || "");
  if (given.length !== expected.length || !timingSafeEqual(given, expected)) {
    return answer(403, "the server and Vercel have a different SMTP_PASS");
  }

  const { to, subject, text } = (await request.json().catch(() => null)) || {};
  if (![to, subject, text].every((v) => typeof v === "string") || !ONE_ADDRESS.test(to) || subject.length > 300 || text.length > 20000) {
    return answer(400, "email not allowed");
  }

  const host = (process.env.SMTP_HOST || "smtp.gmail.com").trim();
  const port = Number(process.env.SMTP_PORT) || 465;
  const mail = nodemailer.createTransport({
    host, port, auth: { user, pass },
    secure: port === 465,
    requireTLS: host !== "127.0.0.1", // never send the password unencrypted, except in the tests
    connectionTimeout: 8000, greetingTimeout: 8000, socketTimeout: 12000,
  });
  let connected = false;
  try {
    await mail.verify(); // connects and signs in, so a failure here is safe to repeat
    connected = true;
    await mail.sendMail({ from: `404 Found <${user}>`, to, subject, text });
    return answer(200, "sent");
  } catch (error) {
    const code = error.responseCode || 0;
    if (code >= 400 && code < 500) return answer(502, `Gmail is busy (${code})`);
    if (error.code === "EAUTH") return answer(403, "Gmail refused SMTP_USER or SMTP_PASS. It needs an app password");
    if (code >= 500) return answer(400, `Gmail refused the email (${code})`);
    if (!connected) return answer(502, `could not reach Gmail (${error.code || "unknown"})`);
    return answer(424, "Gmail did not confirm the email"); // it may have been sent, so the server must not repeat it
  }
}
