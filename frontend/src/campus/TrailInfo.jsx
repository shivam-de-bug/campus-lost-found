import ItemRows from "../components/ItemRows";
import { formatLocation } from "../utils/formatLocation";
import { CloseButton } from "./Icon";
import { placeById } from "./places";
import { SINCE } from "./trail";

const dayOf = (seconds) => new Date(seconds * 1000).toLocaleDateString("en-GB", { day: "numeric", month: "short" });

// "Where did you go?": the places chosen on the map, and what was found there and on the way.
// For a lost report (`visiting`) only their number; the report lists them.
export default function TrailInfo({ trail, found, visiting = false, onDone, onChange, onOpenItem, onClose }) {
  const { ids, since } = trail, total = found.there.length + found.along.length;
  const list = (title, items) => items.length > 0 && (
    <>
      <h3>{title}</h3>
      <ItemRows rows={items.map((item) => ({
        id: item.filename, item, title: item.description || item.category || "Unnamed item", text: formatLocation(item.location),
        side: item.timestamp && dayOf(item.timestamp), onOpen: () => onOpenItem(item, null),
      }))} />
    </>
  );
  return (
    <section className="cm-info" aria-label="Where did you go?">
      <div className="cm-info-top">
        <div>{!visiting && <h2>Where did you go?</h2>}<p>{ids.length ? "Tap more places, in the order you went" : "Tap the places on the map, or search for them above"}</p></div>
        {!visiting && <CloseButton onClick={onClose} />}
      </div>
      {ids.length > 0 && (
        <>
          <ol className="cm-trail">
            {ids.map((id, i) => <li key={id}><i>{i + 1}</i>{placeById.get(id).name}<button type="button" aria-label={`Remove ${placeById.get(id).name}`} onClick={() => onChange({ ...trail, ids: ids.filter((other) => other !== id) })}>×</button></li>)}
          </ol>
          {!visiting && <div className="cm-since">
            <span>Handed in or found</span>
            <div className="cm-chips" role="group" aria-label="Handed in or found">{SINCE.map(([id, label]) => <button key={id} type="button" aria-pressed={since === id} onClick={() => onChange({ ...trail, since: id })}>{label}</button>)}</div>
          </div>}
          {visiting ? total > 0 && <p role="status" className="cm-also">{total === 1 ? "1 item was" : `${total} items were`} found on your way this week. You can look at {total === 1 ? "it" : "them"} next.</p>
            : total ? <>{list("Found at these places", found.there)}{list("Found along the way", found.along)}</>
            : <p role="status" className="cm-also">Nothing found there in this time.</p>}
        </>
      )}
      {visiting && <button type="button" className="btn-primary cm-go" disabled={!ids.length} onClick={onDone}>{ids.length > 1 ? "Use these places" : "Use this place"}</button>}
    </section>
  );
}
