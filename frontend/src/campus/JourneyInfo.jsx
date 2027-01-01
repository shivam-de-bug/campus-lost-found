import { CloseButton, Icon } from "./Icon";
import { placeById } from "./places";

// The journey of somebody's own item: where it was lost, where it was found, and where it waits for them
export default function JourneyInfo({ stops, onWay, onClose }) {
  const last = stops.at(-1), waits = last.what.includes("Waits for you here");
  return (
    <section className="cm-info" aria-label="The way of your item">
      <div className="cm-info-top"><div><h2>The way of your item</h2></div><CloseButton onClick={onClose} /></div>
      <ol className="cm-journey">
        {stops.map(({ id, what }, i) => <li key={`${i} ${id}`}><i>{i + 1}</i><span><strong>{placeById.get(id).name}</strong>{what.join(", ").replace(/, (.)/g, (_, c) => `, ${c.toLowerCase()}`)}</span></li>)}
      </ol>
      {waits && <button type="button" className="soft-btn cm-go" onClick={() => onWay(last.id)}><Icon d="M3 11 21 3l-8 18-2-8-8-2z" />Show the way there</button>}
    </section>
  );
}
