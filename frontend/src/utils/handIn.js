// A student reported it but still has it: no guard has confirmed that it is at the desk
export const notHandedIn = (item) => Boolean(item.not_received) && ["held", "ready"].includes(item.status || "held");

// The status that staff lists show and filter by
export const stateOf = (item) => (notHandedIn(item) ? "coming" : item.status || "held");

// Approved for the person looking at it, who has to wait until it is there
export const comingForMe = (item) => item?.status === "ready" && Boolean(item.claimed_by_me) && notHandedIn(item);
