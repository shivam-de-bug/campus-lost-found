import {
  BellIcon, BoxIcon, ChatIcon, ClipboardCheckIcon, DashboardIcon, FileTextIcon, MapIcon, PlusCircleIcon, ShieldCheckIcon, TrendingUpIcon, UsersIcon,
} from "../components/Icons";
import { isAnswered, isPending } from "./claimStatus";

// Claims and disputes that a guard still has to decide
export const countWaiting = (claims, items) =>
  claims.filter((c) => isPending(c) && isAnswered(c)).length + items.filter((i) => i.status === "disputed").length;

// The staff menus (Sidebar.jsx), used by the staff pages and by Profile
export const adminLinks = (waiting, unread) => [
  { id: "dashboard", label: "Dashboard", Icon: DashboardIcon },
  { id: "items", label: "Items", Icon: BoxIcon },
  { id: "claims", label: "Claims", Icon: ShieldCheckIcon, count: waiting },
  { id: "trends", label: "Trends", Icon: TrendingUpIcon, inMore: true },
  { id: "reports", label: "Reports", Icon: FileTextIcon, inMore: true },
  { id: "chat", label: "Chat", Icon: ChatIcon },
  { id: "map", label: "Campus Map", Icon: MapIcon, inMore: true, to: "/campus-map" },
  { id: "staff", label: "Staff", Icon: UsersIcon, inMore: true },
  { id: "alerts", label: "Alerts", Icon: BellIcon, count: unread, inHeader: true },
];

export const guardLinks = (t, waiting, unread) => [
  { id: "desk", label: t("desk"), Icon: BoxIcon },
  { id: "add", label: t("addItemShort"), Icon: PlusCircleIcon },
  { id: "claims", label: t("claims"), Icon: ShieldCheckIcon, count: waiting },
  { id: "given", label: t("handedOver"), Icon: ClipboardCheckIcon },
  { id: "chat", label: t("chat"), Icon: ChatIcon },
  { id: "map", label: t("campusMap"), Icon: MapIcon, inProfile: true, to: "/campus-map" },
  { id: "alerts", label: t("alerts"), Icon: BellIcon, count: unread, inHeader: true },
];
