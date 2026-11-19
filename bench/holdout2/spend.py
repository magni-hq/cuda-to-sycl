"""Month-to-date Modal spend of the audit's own apps (cu2sycl-audit-*)."""
import json, subprocess
d = json.loads(subprocess.run(["python", "-m", "modal", "billing", "report", "--for", "this month", "--json"],
                              capture_output=True, text=True).stdout)
rows = d if isinstance(d, list) else d.get("data", d)
tot = {}
for r in rows:
    k = r.get("Description") or r.get("description") or ""
    if k.startswith("cu2sycl-audit"):
        tot[k] = tot.get(k, 0) + float(r.get("Cost") or r.get("cost") or 0)
print(round(sum(tot.values()), 2), {k: round(v, 2) for k, v in tot.items()})
