const sampleSelect = document.getElementById("sampleSelect");
const predictBtn = document.getElementById("predictBtn");
const resultBox = document.getElementById("result");

function showResult(html) {
  resultBox.innerHTML = html;
  resultBox.classList.remove("hidden");
}

function escapeHtml(s) {
  return String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

// Safe JSON reader: if the backend returns HTML/text on errors, avoid JSON parse crashes.
async function safeJson(res) {
  const text = await res.text();
  try {
    return { ok: true, data: JSON.parse(text) };
  } catch {
    return { ok: false, data: null, raw: text };
  }
}

async function loadSamples() {
  try {
    const res = await fetch("/api/samples", { cache: "no-store" });

    const parsed = await safeJson(res);
    if (!parsed.ok) {
      throw new Error(`Non-JSON response from /api/samples: ${parsed.raw?.slice(0, 200) || ""}`);
    }

    if (!res.ok) {
      const detail = parsed.data?.detail || parsed.data?.error || res.statusText;
      throw new Error(`Server error (${res.status}): ${detail}`);
    }

    // Backend returns: { samples: [...] }
    const samples = Array.isArray(parsed.data?.samples) ? parsed.data.samples : [];

    sampleSelect.innerHTML = `<option value="">-- Select a sample --</option>`;

    samples.forEach((item, idx) => {
      // Accept either "id" or legacy "sample_id"
      const id =
        item?.id !== undefined ? item.id :
        item?.sample_id !== undefined ? item.sample_id :
        idx;

      // Accept either "preview" as string, or legacy "preview" array
      let previewText = "";
      if (typeof item?.preview === "string") {
        previewText = item.preview;
      } else if (Array.isArray(item?.preview)) {
        previewText = `[${item.preview.join(", ")}]`;
      }

      const gt = item?.gt_label ? ` | GT: ${item.gt_label}` : "";
      const prev = previewText ? ` | preview: ${previewText}` : "";

      const opt = document.createElement("option");
      opt.value = Number(id);
      opt.textContent = `Sample #${id}${gt}${prev}`;
      sampleSelect.appendChild(opt);
    });

    predictBtn.disabled = true;
  } catch (err) {
    predictBtn.disabled = true;
    showResult(
      `<b>Error:</b> Failed to load samples. Make sure the backend server is running.
       <div class="small">${escapeHtml(err?.message || err)}</div>`
    );
    console.error(err);
  }
}

sampleSelect.addEventListener("change", () => {
  predictBtn.disabled = !sampleSelect.value;
});

predictBtn.addEventListener("click", async () => {
  const sampleIndex = Number(sampleSelect.value);
  if (!Number.isFinite(sampleIndex)) return;

  showResult("Predicting...");

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      // Backend expects "sample_index"
      body: JSON.stringify({ sample_index: sampleIndex })
    });

    const parsed = await safeJson(res);
    if (!parsed.ok) {
      throw new Error(`Non-JSON response from /api/predict: ${parsed.raw?.slice(0, 200) || ""}`);
    }

    const data = parsed.data;

    if (!res.ok) {
      const detail = data?.detail || data?.error || res.statusText;
      showResult(`<b>Error:</b> ${escapeHtml(detail)}`);
      return;
    }

    // Support either the "pipeline" format or the legacy "stage1/stage2" format.
    const stage1 = data.stage1 || {};
    const stage2 = data.stage2 || {};

    // Preferred new keys (example): { binary: "Normal"/"Attack", confidence, attack_type }
    // Fallback to legacy: stage1.decision == "attack"/"normal"
    const binary =
      typeof data.binary === "string" ? data.binary :
      (stage1?.decision === "attack" ? "Attack" :
       stage1?.decision === "normal" ? "Normal" : "Unknown");

    const binaryLower = String(binary).toLowerCase();
    const isAttack = binaryLower === "attack";

    const badgeClass = isAttack ? "attack" : "normal";
    const badgeText = String(binary).toUpperCase();

    const errVal =
      data.reconstruction_error ?? stage1?.reconstruction_error ?? null;
    const thrVal =
      data.threshold ?? stage1?.threshold ?? null;

    const confVal =
      data.confidence ?? null;

    let html = `
      <div>
        <b>Stage 1:</b>
        <span class="badge ${badgeClass}">${escapeHtml(badgeText)}</span>
      </div>
      <div class="small">
        Reconstruction Error: <b>${Number.isFinite(errVal) ? errVal.toFixed(6) : escapeHtml(errVal ?? "N/A")}</b> |
        Threshold: <b>${Number.isFinite(thrVal) ? thrVal.toFixed(6) : escapeHtml(thrVal ?? "N/A")}</b>
        ${confVal !== null ? ` | Confidence: <b>${(Number(confVal) * 100).toFixed(2)}%</b>` : ""}
      </div>
    `;

    if (isAttack) {
      const attackType =
        data.attack_type ||
        stage2?.attack_type ||
        "Unknown";

      const attackProb =
        data.attack_confidence ??
        stage2?.confidence ??
        null;

      html += `
        <hr style="border:0;border-top:1px solid rgba(255,255,255,.12);margin:12px 0;">
        <div><b>Stage 2:</b> Attack Type = <b>${escapeHtml(attackType)}</b>
        ${attackProb !== null ? ` | Confidence: <b>${(Number(attackProb) * 100).toFixed(2)}%</b>` : ""}
        </div>
        <div class="small">Stage 2 uses the ANN (5-class) classifier.</div>
      `;
    }

    const gt =
      data.ground_truth ||
      data.gt_label ||
      null;

    if (gt) {
      html += `<div class="small">Ground Truth (from file): <b>${escapeHtml(gt)}</b></div>`;
    }

    showResult(html);
  } catch (err) {
    showResult(
      `<b>Error:</b> Failed to fetch prediction.
       <div class="small">${escapeHtml(err?.message || err)}</div>`
    );
    console.error(err);
  }
});

loadSamples();

