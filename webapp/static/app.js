// ==============================================================================
// ChromaLux Web UI — Interactive Frontend Logic (Vanilla JS)
// ==============================================================================

document.addEventListener("DOMContentLoaded", () => {
    // DOM Elements
    const dropZone = document.getElementById("dropZone");
    const fileInput = document.getElementById("fileInput");
    const sampleChips = document.querySelectorAll(".sample-chip");
    const modelSelect = document.getElementById("modelSelect");
    const modelBadge = document.getElementById("modelBadge");

    const autoGainToggle = document.getElementById("autoGainToggle");
    const brightnessSlider = document.getElementById("brightnessSlider");
    const brightnessVal = document.getElementById("brightnessVal");
    const enhanceBtn = document.getElementById("enhanceBtn");

    const viewerPlaceholder = document.getElementById("viewerPlaceholder");
    const splitViewWrapper = document.getElementById("splitViewWrapper");
    const splitContainer = document.getElementById("splitContainer");
    const clippedLayer = document.getElementById("clippedLayer");
    const splitDivider = document.getElementById("splitDivider");

    const originalImage = document.getElementById("originalImage");
    const enhancedImage = document.getElementById("enhancedImage");

    const modeSplitBtn = document.getElementById("modeSplitBtn");
    const modeSideBtn = document.getElementById("modeSideBtn");
    const downloadBtn = document.getElementById("downloadBtn");
    const resetZoomBtn = document.getElementById("resetZoomBtn");

    const statsSection = document.getElementById("statsSection");
    const statLatency = document.getElementById("statLatency");
    const statResolution = document.getElementById("statResolution");
    const statMode = document.getElementById("statMode");
    const statDevice = document.getElementById("statDevice");

    let currentFile = null;
    let isDraggingSplit = false;
    let enhancedBase64 = null;

    // --- 1. Model Badge Update ---
    function updateModelBadge() {
        const selected = modelSelect.value;
        if (selected.includes("rgb")) {
            modelBadge.textContent = "Direct-RGB (20.32 dB)";
            modelBadge.className = "badge badge-success";
        } else if (selected.includes("native")) {
            modelBadge.textContent = "Scene-Adaptive";
            modelBadge.className = "badge badge-success";
        } else if (selected.includes("ssim")) {
            modelBadge.textContent = "SSIM Peak";
            modelBadge.className = "badge badge-success";
        } else {
            modelBadge.textContent = "Phase 3 Base";
            modelBadge.className = "badge";
        }
    }
    modelSelect.addEventListener("change", () => {
        updateModelBadge();
        if (currentFile) runInference();
    });
    updateModelBadge();

    // --- 2. Brightness Slider & Toggles ---
    brightnessSlider.addEventListener("input", (e) => {
        brightnessVal.textContent = `${parseFloat(e.target.value).toFixed(2)}×`;
    });
    brightnessSlider.addEventListener("change", () => {
        if (currentFile) runInference();
    });

    autoGainToggle.addEventListener("change", () => {
        if (currentFile) runInference();
    });

    // --- 3. Upload & File Handling ---
    dropZone.addEventListener("click", () => fileInput.click());

    fileInput.addEventListener("change", (e) => {
        if (e.target.files && e.target.files[0]) {
            handleSelectedFile(e.target.files[0]);
        }
    });

    dropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropZone.classList.add("drag-over");
    });

    dropZone.addEventListener("dragleave", () => {
        dropZone.classList.remove("drag-over");
    });

    dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropZone.classList.remove("drag-over");
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
            handleSelectedFile(e.dataTransfer.files[0]);
        }
    });

    function handleSelectedFile(file) {
        currentFile = file;
        enhanceBtn.disabled = false;
        sampleChips.forEach(c => c.classList.remove("active"));
        runInference();
    }

    // Sample preset chips
    sampleChips.forEach(chip => {
        chip.addEventListener("click", async () => {
            const sampleName = chip.getAttribute("data-sample");
            sampleChips.forEach(c => c.classList.remove("active"));
            chip.classList.add("active");

            try {
                const response = await fetch(`/static/samples/${sampleName}`);
                const blob = await response.blob();
                currentFile = new File([blob], sampleName, { type: "image/jpeg" });
                enhanceBtn.disabled = false;
                runInference();
            } catch (err) {
                console.error("Failed to load sample image:", err);
            }
        });
    });

    enhanceBtn.addEventListener("click", () => {
        if (currentFile) runInference();
    });

    // --- 4. Inference Execution ---
    async function runInference() {
        if (!currentFile) return;

        setLoading(true);

        const formData = new FormData();
        formData.append("image", currentFile);
        formData.append("model", modelSelect.value);
        formData.append("auto_gain", autoGainToggle.checked);
        formData.append("brightness_gain", brightnessSlider.value);

        try {
            const res = await fetch("/api/enhance", {
                method: "POST",
                body: formData
            });

            const data = await res.json();
            if (!res.ok || data.error) {
                alert(`Enhancement Error: ${data.error || "Failed to process"}`);
                setLoading(false);
                return;
            }

            // Display Results
            originalImage.src = data.original;
            enhancedImage.src = data.enhanced;
            enhancedBase64 = data.enhanced;

            // Update Telemetry
            statLatency.textContent = `${data.latency_ms} ms`;
            statResolution.textContent = data.resolution;
            statMode.textContent = data.model_used.includes("rgb") ? "Direct-RGB" : "HVI Space";
            statDevice.textContent = data.device;
            statsSection.classList.remove("hidden");

            // Show Viewer
            viewerPlaceholder.classList.add("hidden");
            splitViewWrapper.classList.remove("hidden");

            // Wait for images to load before syncing geometry
            enhancedImage.onload = () => {
                syncLayers();
                setSplitPosition(50);
            };

        } catch (err) {
            console.error(err);
            alert("Network or inference error: " + err.message);
        } finally {
            setLoading(false);
        }
    }

    function setLoading(isLoading) {
        enhanceBtn.disabled = isLoading;
        const btnText = enhanceBtn.querySelector(".btn-text");
        const btnSpinner = enhanceBtn.querySelector(".btn-spinner");

        if (isLoading) {
            btnText.textContent = "Enhancing...";
            btnSpinner.classList.remove("hidden");
        } else {
            btnText.textContent = "Enhance Image";
            btnSpinner.classList.add("hidden");
        }
    }

    // --- 5. Interactive Before/After Split Slider ---
    function setSplitPosition(pct) {
        const clamped = Math.max(0, Math.min(100, pct));
        clippedLayer.style.width = `${clamped}%`;
        splitDivider.style.left = `${clamped}%`;
    }

    function handleSplitMove(e) {
        if (!isDraggingSplit) return;
        const rect = splitContainer.getBoundingClientRect();
        const clientX = e.touches ? e.touches[0].clientX : e.clientX;
        const pos = ((clientX - rect.left) / rect.width) * 100;
        setSplitPosition(pos);
    }

    splitDivider.addEventListener("mousedown", () => isDraggingSplit = true);
    window.addEventListener("mouseup", () => isDraggingSplit = false);
    window.addEventListener("mousemove", handleSplitMove);

    splitDivider.addEventListener("touchstart", () => isDraggingSplit = true);
    window.addEventListener("touchend", () => isDraggingSplit = false);
    window.addEventListener("touchmove", handleSplitMove);

    // Also click anywhere on container to move slider
    splitContainer.addEventListener("click", (e) => {
        if (splitContainer.classList.contains("side-by-side")) return;
        const rect = splitContainer.getBoundingClientRect();
        const pos = ((e.clientX - rect.left) / rect.width) * 100;
        setSplitPosition(pos);
    });

    // Synchronize dimensions of the original layer to exactly match the enhanced image layer
    function syncLayers() {
        const bounds = enhancedImage.getBoundingClientRect();
        originalImage.style.width = `${enhancedImage.clientWidth}px`;
        originalImage.style.height = `${enhancedImage.clientHeight}px`;
        originalImage.style.left = `${enhancedImage.offsetLeft}px`;
        originalImage.style.top = `${enhancedImage.offsetTop}px`;
    }

    window.addEventListener("resize", () => {
        if (!splitViewWrapper.classList.contains("hidden")) {
            syncLayers();
        }
    });

    // --- 6. View Mode Toggles (Split vs Side-by-Side) ---
    modeSplitBtn.addEventListener("click", () => {
        modeSplitBtn.classList.add("active");
        modeSideBtn.classList.remove("active");
        splitContainer.classList.remove("side-by-side");
        syncLayers();
        setSplitPosition(50);
    });

    modeSideBtn.addEventListener("click", () => {
        modeSideBtn.classList.add("active");
        modeSplitBtn.classList.remove("active");
        splitContainer.classList.add("side-by-side");
    });

    resetZoomBtn.addEventListener("click", () => {
        setSplitPosition(50);
        syncLayers();
    });

    // --- 7. Download Enhanced Result ---
    downloadBtn.addEventListener("click", () => {
        if (!enhancedBase64) return;
        const a = document.createElement("a");
        a.href = enhancedBase64;
        a.download = `chromalux_enhanced_${Date.now()}.jpg`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
    });

    // Auto-select first sample on initial launch if available
    const firstSample = document.querySelector(".sample-chip");
    if (firstSample) {
        firstSample.click();
    }
});
