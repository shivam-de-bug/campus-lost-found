import { useState } from "react";
import API from "../../api/apiClient";
import { CATEGORIES } from "../../utils/categories";
import { noteProgress, withProgress } from "../../utils/progress";
import CustomSelect from "../CustomSelect";
import Form, { FieldNote, SubmitButton } from "../Form";
import { PlacePicks } from "../KeptAt";
import PhotoWays from "../PhotoWays";
import PlaceInput from "../PlaceInput";
import { useToast } from "../ToastContext";
import IntakeTabs from "./IntakeTabs";

const MOST = 20;
const AT_ONCE = 3; // in one request, so that the progress moves and no request takes too long

let reading = Promise.resolve(); // the AI looks at one photo after another

// Several found items from one place: take or choose the photos, check what the AI wrote about each,
// and add them together. `batch` is kept by the page, so looking at another tab loses nothing.
export default function BatchIntake({ batch, setBatch, keptPlaces, items, onTab, onAdded, onDone }) {
  const toast = useToast();
  const [sending, setSending] = useState(false);
  const { rows, location, spot, contact, kept_at } = batch;
  const set = (changes) => setBatch((b) => ({ ...b, ...changes }));
  const setRow = (id, changes) => setBatch((b) => ({ ...b, rows: b.rows.map((r) => (r.id === id ? { ...r, ...(typeof changes === "function" ? changes(r) : changes) } : r)) }));
  const removeRow = (row) => { URL.revokeObjectURL(row.url); setBatch((b) => ({ ...b, rows: b.rows.filter((r) => r.id !== row.id) })); };

  const addPhoto = (file) => {
    const row = { id: crypto.randomUUID?.() || `${Date.now()}-${Math.random()}`, file, url: URL.createObjectURL(file), description: "", category: "", reading: true };
    setBatch((b) => (b.rows.length < MOST ? { ...b, rows: [...b.rows, row] } : b));
    // Fills in only what the guard has not written meanwhile
    reading = reading.then(() => API.readItemPhoto(file)).then(
      ({ tags = {} }) => setRow(row.id, (r) => ({ reading: false, tags, description: r.description || tags.summary || "", category: r.category || tags.suggested_category || "" })),
      () => setRow(row.id, { reading: false }),
    );
  };

  const send = async () => {
    setSending(true);
    const mine = new Set(); // added just now: two alike in one batch are two items
    let added = 0, told = 0, failed = null;
    const queue = rows.filter((r) => !r.same).map((r) => ({ ...r }));
    const total = queue.length;
    try {
      await withProgress("batch", async () => {
        while (queue.length) {
          noteProgress(`${Math.min(total, added + 1)} of ${total}`);
          const group = queue.splice(0, AT_ONCE);
          const form = new FormData();
          Object.entries({ location, spot, contact, kept_at }).forEach(([k, v]) => v && form.append(k, v));
          form.append("details", JSON.stringify(group.map((r) => ({
            description: r.description.trim(), category: r.category, vlm_tags: r.tags ? JSON.stringify(r.tags) : "", ask_if_same: !r.different,
          }))));
          group.forEach((r) => form.append("files", r.file));
          const { results } = await API.reportFoundBatch(form);
          results.forEach((result, i) => {
            const row = group[i];
            if (result.status === "success") {
              mine.add(result.filename);
              added += 1;
              told += result.proactive_alerts || 0;
              removeRow(row);
            } else if (result.status === "same_item" && mine.has(result.filename)) queue.push({ ...row, different: true });
            else if (result.status === "same_item") setRow(row.id, { same: result.filename, problem: "" });
            else setRow(row.id, { problem: result.detail });
          });
        }
      });
    } catch (error) {
      failed = error;
    }
    setSending(false);
    if (added) onAdded();
    const count = `${added} ${added === 1 ? "item" : "items"} added`;
    if (failed) toast.failed(added ? `${count}. The others are still here` : "Could not add the items", failed);
    else if (added === rows.length) {
      toast.success(told ? `${count}. We told people who may have lost them.` : count);
      onDone();
    } else toast.info(`${added ? `${count}. ` : ""}Please check what is left`);
  };

  const busyReading = rows.filter((r) => r.reading).length;
  const toSend = rows.filter((r) => !r.same).length;

  return (
    <div className="animate-slide-up">
      <IntakeTabs value="several" onChange={onTab} />
      <Form className="card batch" onSubmit={send}>
        <div className="batch-shared">
          <label>Location found *
            <PlaceInput name="location" title="Where they were found" value={location} spot={spot} onChange={(place, at) => set({ location: place, spot: at })} placeholder="E.g., Library, LHC C01" required />
            <FieldNote name="location">Enter the place</FieldNote>
          </label>
          <label>Contact *
            <input type="text" name="contact" value={contact} onChange={(e) => set({ contact: e.target.value })} placeholder="Phone or @iiitd.ac.in" required />
            <FieldNote name="contact">Enter your phone number or email</FieldNote>
          </label>
          {keptPlaces && (
            <div>
              <label>Where are they kept?
                <input type="text" name="kept_at" value={kept_at} onChange={(e) => set({ kept_at: e.target.value })} placeholder="E.g., Gate 1, shelf B" maxLength={80} />
              </label>
              <PlacePicks places={keptPlaces} value={kept_at} onPick={(place) => set({ kept_at: place })} />
            </div>
          )}
        </div>

        {rows.length < MOST ? (
          <div className="batch-add">
            <p><strong>{rows.length ? "Add more photos" : "Take one photo of each item"}</strong>{rows.length ? `${rows.length} of up to ${MOST}` : `Up to ${MOST} items. Faces and ID numbers are blurred automatically.`}</p>
            <PhotoWays multiple session gallery="Choose photos" onPick={addPhoto} />
          </div>
        ) : <p className="batch-full">That is the most for one go. Add these first.</p>}
        {/* Not a real field: tells the form whether there is anything to send, and nothing is still being read */}
        <input type="text" name="photos" className="photo-given" tabIndex={-1} aria-hidden="true" required value={toSend && !busyReading ? "yes" : ""} onChange={() => {}} />

        {rows.length > 0 && (
          <ul className="batch-rows">
            {rows.map((row, i) => {
              const known = row.same && items.find((item) => item.filename === row.same);
              const photo = known && API.getSmallPhotoUrl(known.filename);
              return (
                <li key={row.id}>
                  <img src={row.url} alt={`Item ${i + 1}`} />
                  {row.same ? (
                    <div className="batch-same">
                      {photo && <img src={photo} alt="The item handed in before" />}
                      <div>
                        <p><strong>Is it this one?</strong>{known ? known.description || known.category : "Something similar"} was handed in lately.</p>
                        <div>
                          <button type="button" className="btn-secondary" onClick={() => removeRow(row)}>Yes, leave it out</button>
                          <button type="button" className="btn-primary" onClick={() => setRow(row.id, { same: null, different: true })}>No, add mine</button>
                        </div>
                      </div>
                    </div>
                  ) : (
                    <div className="batch-fields">
                      <input type="text" name={`description-${row.id}`} aria-label={`Description of item ${i + 1}`} value={row.description} maxLength={1000} required
                        placeholder={row.reading ? "The AI is looking at the photo..." : "Describe the item"} onChange={(e) => setRow(row.id, { description: e.target.value })} />
                      <CustomSelect field name={`category-${row.id}`} required label={`Category of item ${i + 1}`} placeholder="Category" value={row.category} options={CATEGORIES} onChange={(category) => setRow(row.id, { category })} />
                      {row.problem && <p role="alert">{row.problem}</p>}
                    </div>
                  )}
                  <button type="button" className="details-close" aria-label={`Remove item ${i + 1}`} onClick={() => removeRow(row)}><i className="fas fa-times"></i></button>
                </li>
              );
            })}
          </ul>
        )}

        <div className="report-end">
          <label className="batch-consent">
            <input type="checkbox" name="consent" required checked={Boolean(batch.agreed)} onChange={(e) => set({ agreed: e.target.checked })} />
            <span>I agree to storing these reports. They leave the site after 30 days if nobody claims the items, or two weeks after their owners get them. The admins keep a text record.</span>
          </label>
          <SubmitButton disabled={sending} className="btn-primary">
            {busyReading ? `Reading ${busyReading} ${busyReading === 1 ? "photo" : "photos"}...` : toSend ? `Add ${toSend} ${toSend === 1 ? "item" : "items"}` : "Add items"}
          </SubmitButton>
        </div>
      </Form>
    </div>
  );
}
