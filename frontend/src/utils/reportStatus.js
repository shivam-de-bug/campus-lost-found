import { notHandedIn } from "./handIn";
import { MAIN_DESK } from "./places";

const STATUS = {
  claimed: { label: "Handed over", tone: "done", next: "It has been given to its owner. The entry is removed two weeks after that." },
  resolved: { label: "Closed", tone: "done", next: "This report is closed. Nothing more is needed." },
  ready: { label: "Being collected", tone: "done", next: "The owner was found and is coming to collect it." },
  disputed: { label: "Disputed", tone: "alert", next: "Someone questioned who owns this. Security checks it before anyone gets it." },
  lost: { label: "Lost", tone: "lost", next: "New items are compared with your report. You get an alert when something similar turns up." },
};
const HELD = { label: "Held at security", tone: "held", next: "It stays with security until its owner claims it." };

const BRING = `Please take it to the ${MAIN_DESK}. This changes as soon as a guard has received it.`;
const COMING = { label: "Hand it in", tone: "alert", next: BRING };
const WANTED = { label: "Owner waiting", tone: "alert", next: `The owner was found and is waiting. ${BRING}` };

// { label, tone, next }: a report's state in words, its colour, and what happens next.
export const reportStatus = (item) => (notHandedIn(item) && (item.status === "ready" ? WANTED : COMING)) || STATUS[item.status] || HELD;
