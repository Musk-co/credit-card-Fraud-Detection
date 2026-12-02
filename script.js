const API_URL = "http://127.0.0.1:8000";
const vFields = document.querySelector("#v-fields");
const form = document.querySelector("#transaction-form");
const button = document.querySelector("#submit-button");
const message = document.querySelector("#message");
const result = document.querySelector("#result");

for (let index = 1; index <= 28; index += 1) {
  const label = document.createElement("label");
  label.htmlFor = `v${index}`;
  label.textContent = `V${index}`;

  const input = document.createElement("input");
  input.id = `v${index}`;
  input.name = `v${index}`;
  input.type = "number";
  input.step = "any";
  input.value = "0";
  input.required = true;
  label.append(input);
  vFields.append(label);
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  message.textContent = "";
  result.hidden = true;
  button.disabled = true;
  button.textContent = "Estimating…";

  const payload = Object.fromEntries(
    [...new FormData(form)].map(([name, value]) => [name, Number(value)])
  );

  try {
    const response = await fetch(`${API_URL}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const body = await response.json();

    if (!response.ok) {
      const detail = Array.isArray(body.detail)
        ? body.detail.map((item) => item.msg).join("; ")
        : body.detail;
      throw new Error(detail || "The API could not score this transaction.");
    }

    document.querySelector("#probability").textContent =
      `${(body.fraud_probability * 100).toFixed(2)}%`;
    document.querySelector("#risk-score").textContent = `${body.risk_score} / 100`;
    document.querySelector("#risk-category").textContent = body.risk_category;
    document.querySelector("#model-decision").textContent = body.model_decision;
    document.querySelector("#result-disclaimer").textContent = body.disclaimer;
    result.hidden = false;
  } catch (error) {
    message.textContent =
      error instanceof TypeError
        ? "Could not reach the API. Check that FastAPI is running at 127.0.0.1:8000."
        : error.message;
  } finally {
    button.disabled = false;
    button.textContent = "Estimate risk";
  }
});