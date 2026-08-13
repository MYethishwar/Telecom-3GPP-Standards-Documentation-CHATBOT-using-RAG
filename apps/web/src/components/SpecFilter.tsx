import { useEffect, useState } from "react";
import { fetchSpecs, type Spec } from "../api";

interface Props {
  selected: string[];
  onChange: (specIds: string[]) => void;
}

/** Lets a user scope a question to specific specs before asking -- mostly
 * useful when a spec number appears in several places (e.g. "23.501" and
 * "23.502" both discuss PDU sessions) and the free-text query-analysis
 * regex in retrieval/query_analysis.py didn't catch an explicit mention. */
export function SpecFilter({ selected, onChange }: Props) {
  const [specs, setSpecs] = useState<Spec[]>([]);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    fetchSpecs()
      .then(setSpecs)
      .catch(() => setSpecs([]));
  }, []);

  function toggle(specId: string) {
    onChange(selected.includes(specId) ? selected.filter((s) => s !== specId) : [...selected, specId]);
  }

  return (
    <div className="spec-filter">
      <button type="button" className="spec-filter__toggle" onClick={() => setOpen((o) => !o)}>
        {selected.length === 0 ? "All specs" : `${selected.length} spec${selected.length === 1 ? "" : "s"} selected`} ▾
      </button>
      {open && (
        <div className="spec-filter__menu">
          {specs.map((s) => (
            <label key={s.spec_id} className="spec-filter__item">
              <input
                type="checkbox"
                checked={selected.includes(s.spec_id)}
                onChange={() => toggle(s.spec_id)}
              />
              <span className="spec-filter__id">TS {s.spec_id}</span>
              <span className="spec-filter__title">{s.short_title}</span>
            </label>
          ))}
        </div>
      )}
    </div>
  );
}
