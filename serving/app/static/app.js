const form = document.getElementById("upload-form");
const imageInput = document.getElementById("image-input");
const statusEl = document.getElementById("status");
const resultEl = document.getElementById("result");
const outputImage = document.getElementById("output-image");
const downloadLink = document.getElementById("download-link");
const submitBtn = document.getElementById("submit-btn");

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = imageInput.files?.[0];
  if (!file) {
    statusEl.textContent = "Please choose an image first.";
    return;
  }

  submitBtn.disabled = true;
  statusEl.textContent = "Colorizing...";
  resultEl.classList.add("hidden");

  try {
    const formData = new FormData();
    formData.append("image", file);

    const response = await fetch("/colorize", {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      const payload = await response.json().catch(() => ({}));
      throw new Error(payload.detail || "Colorization failed.");
    }

    const blob = await response.blob();
    const objectUrl = URL.createObjectURL(blob);
    outputImage.src = objectUrl;
    downloadLink.href = objectUrl;
    statusEl.textContent = "Done.";
    resultEl.classList.remove("hidden");
  } catch (error) {
    statusEl.textContent = error.message || "Colorization failed.";
  } finally {
    submitBtn.disabled = false;
  }
});

