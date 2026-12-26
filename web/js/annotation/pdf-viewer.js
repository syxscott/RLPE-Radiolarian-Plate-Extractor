import * as pdfjs from "/web/vendor/pdfjs/pdf.min.mjs";

pdfjs.GlobalWorkerOptions.workerSrc = "/web/vendor/pdfjs/pdf.worker.min.mjs";

const MIN_SCALE = 0.25;
const MAX_SCALE = 4;
const API_KEY_STORAGE_KEY = "rlpe.apiAccessKey";
const RECT_TOOLS = new Set(["rect", "chart"]);

function clamp(value, min, max) {
    return Math.min(max, Math.max(min, value));
}

function normalizedBbox(left, top, right, bottom, viewport) {
    return [
        clamp(left / viewport.width, 0, 1),
        clamp(top / viewport.height, 0, 1),
        clamp(right / viewport.width, 0, 1),
        clamp(bottom / viewport.height, 0, 1)
    ];
}

function pdfBbox(left, top, right, bottom, viewport) {
    const pointA = viewport.convertToPdfPoint(left, top);
    const pointB = viewport.convertToPdfPoint(right, bottom);
    return [
        Math.min(pointA[0], pointB[0]),
        Math.min(pointA[1], pointB[1]),
        Math.max(pointA[0], pointB[0]),
        Math.max(pointA[1], pointB[1])
    ];
}

function rangeViewportBbox(range, container) {
    const containerRect = container.getBoundingClientRect();
    const rects = [...range.getClientRects()].filter((rect) => rect.width > 0 || rect.height > 0);
    if (rects.length === 0) {
        const rect = range.getBoundingClientRect();
        rects.push(rect);
    }
    const left = Math.min(...rects.map((rect) => rect.left)) - containerRect.left;
    const top = Math.min(...rects.map((rect) => rect.top)) - containerRect.top;
    const right = Math.max(...rects.map((rect) => rect.right)) - containerRect.left;
    const bottom = Math.max(...rects.map((rect) => rect.bottom)) - containerRect.top;
    return [left, top, right, bottom];
}

function closestTextSpan(node, root) {
    const element = node?.nodeType === Node.ELEMENT_NODE ? node : node?.parentElement;
    return element?.closest?.("[data-pdf-text-index]") || null;
}

function offsetWithinTextSpan(node, offset, span) {
    try {
        const range = document.createRange();
        range.selectNodeContents(span);
        range.setEnd(node, offset);
        return range.toString().length;
    } catch {
        return 0;
    }
}

function textOffsetWithinTextLayer(root, node, offset) {
    try {
        const range = document.createRange();
        range.selectNodeContents(root);
        range.setEnd(node, offset);
        const fragment = range.cloneContents();
        let length = 0;
        const walker = document.createTreeWalker(fragment, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT);
        while (walker.nextNode()) {
            const current = walker.currentNode;
            if (current.nodeType === Node.TEXT_NODE) {
                length += current.nodeValue.length;
            } else if (current.nodeName === "BR") {
                length += 1;
            }
        }
        return length;
    } catch {
        return null;
    }
}

export class PDFViewer {
    constructor(container, overlayContainer) {
        if (!container || !overlayContainer) {
            throw new Error("PDFViewer 需要 canvas 容器和覆盖层容器。");
        }

        const Konva = globalThis.Konva;
        if (!Konva) {
            throw new Error("Konva 未加载，请检查 /web/vendor/konva.min.js。");
        }

        this.container = container;
        this.overlayContainer = overlayContainer;
        this.handlers = new Map();
        this.documentId = null;
        this.pdf = null;
        this.loadingTask = null;
        this.page = null;
        this.pageNo = 1;
        this.scale = 1.5;
        this.tool = "select";
        this.viewport = null;
        this.regions = [];
        this.loadSequence = 0;
        this.renderSequence = 0;
        this.renderTask = null;
        this.textLayer = null;
        this.textLayerElement = null;
        this.textItems = [];
        this.pageText = "";
        this.textItemOffsets = [];
        this.hasText = true;
        this.ocrLayer = null;
        this.ocrSpans = [];
        this.ocrStatus = "not-needed";
        this.drawing = null;

        this.stage = new Konva.Stage({
            container: overlayContainer,
            width: 1,
            height: 1
        });
        this.layer = new Konva.Layer({ listening: true });
        this.stage.add(this.layer);
        this.bindOverlayEvents();
        this.setTool("select");
    }

    on(name, callback) {
        if (typeof name !== "string" || typeof callback !== "function") {
            throw new TypeError("on(name, callback) 需要字符串事件名和函数回调。");
        }
        this.handlers.set(name, [...(this.handlers.get(name) || []), callback]);
    }

    onTextSelection(callback) {
        this.on("text-selection", callback);
    }

    emit(name, payload) {
        for (const callback of this.handlers.get(name) || []) {
            callback(payload);
        }
    }

    async load(documentId) {
        if (typeof documentId !== "string" || !documentId.trim()) {
            throw new TypeError("documentId 必须是非空字符串。");
        }

        const sequence = ++this.loadSequence;
        ++this.renderSequence;
        this.cancelActiveRender();
        this.clearPage();
        await this.destroyCurrentDocument();
        if (sequence !== this.loadSequence) {
            return;
        }

        this.documentId = documentId;
        const url = `/annotations/documents/${encodeURIComponent(documentId)}/file`;
        let apiKey = "";
        try {
            apiKey = localStorage.getItem(API_KEY_STORAGE_KEY)?.trim() || "";
        } catch {
            // Keep the existing unauthenticated behavior when storage is unavailable.
        }
        const loadingTask = pdfjs.getDocument({
            url,
            cMapUrl: "/web/vendor/pdfjs/cmaps/",
            cMapPacked: true,
            wasmUrl: "/web/vendor/pdfjs/wasm/",
            standardFontDataUrl: "/web/vendor/pdfjs/standard_fonts/",
            ...(apiKey ? { httpHeaders: { "X-API-Key": apiKey } } : {})
        });
        this.loadingTask = loadingTask;

        try {
            const pdf = await loadingTask.promise;
            if (sequence !== this.loadSequence) {
                await pdf.destroy();
                return;
            }
            this.pdf = pdf;
            this.emit("document-loaded", {
                documentId,
                numPages: pdf.numPages
            });
        } finally {
            if (this.loadingTask === loadingTask) {
                this.loadingTask = null;
            }
        }
    }

    async renderPage(pageNo) {
        if (!this.pdf) {
            throw new Error("请先调用 load(documentId)。");
        }
        if (!Number.isInteger(pageNo) || pageNo < 1 || pageNo > this.pdf.numPages) {
            throw new RangeError(`页码必须位于 1–${this.pdf.numPages}。`);
        }

        const sequence = ++this.renderSequence;
        this.cancelActiveRender();
        this.cancelDrawing();
        this.emit("page-render-started", { pageNo });

        let renderOk = false;
        let renderError;
        try {
            this.emit("render-started", { pageNo, renderId: sequence });

            const page = await this.pdf.getPage(pageNo);
            if (sequence !== this.renderSequence) {
                page.cleanup();
                return;
            }
            this.page?.cleanup();
            this.page = page;
            const viewport = page.getViewport({ scale: this.scale });
            const totalScaleFactor = this.scale * (viewport.userUnit ?? 1);
            const outputScale = Math.max(1, Math.min(globalThis.devicePixelRatio || 1, 3));
            const renderViewport = page.getViewport({ scale: this.scale * outputScale });
            const canvas = document.createElement("canvas");
            canvas.width = Math.ceil(renderViewport.width);
            canvas.height = Math.ceil(renderViewport.height);
            canvas.style.width = `${viewport.width}px`;
            canvas.style.height = `${viewport.height}px`;
            canvas.setAttribute("aria-label", `PDF 第 ${pageNo} 页`);
            const context = canvas.getContext("2d", { alpha: false });

            const renderTask = page.render({ canvasContext: context, viewport: renderViewport });
            this.renderTask = renderTask;
            try {
                await renderTask.promise;
            } catch (error) {
                if (sequence === this.renderSequence) {
                    throw error;
                }
                return;
            } finally {
                if (this.renderTask === renderTask) {
                    this.renderTask = null;
                }
            }

            const textContent = await page.getTextContent();
            const textLayerElement = document.createElement("div");
            textLayerElement.className = "textLayer";
            textLayerElement.setAttribute("aria-label", `PDF 第 ${pageNo} 页文本层`);
            textLayerElement.style.setProperty("--scale-factor", String(this.scale));
            textLayerElement.style.setProperty("--total-scale-factor", String(totalScaleFactor));
            textLayerElement.style.setProperty("--scale-round-x", "0.01px");
            textLayerElement.style.setProperty("--scale-round-y", "0.01px");

            const textLayer = new pdfjs.TextLayer({
                textContentSource: textContent,
                container: textLayerElement,
                viewport
            });
            textLayerElement.style.width = `${viewport.width}px`;
            textLayerElement.style.height = `${viewport.height}px`;
            this.textLayer = textLayer;
            await textLayer.render();

            if (sequence !== this.renderSequence) {
                textLayer.cancel();
                return;
            }

            this.pageNo = pageNo;
            this.viewport = viewport;
            this.container.style.width = `${viewport.width}px`;
            this.container.style.height = `${viewport.height}px`;
            this.container.style.setProperty("--scale-factor", String(this.scale));
            this.container.style.setProperty("--total-scale-factor", String(totalScaleFactor));
            this.overlayContainer.style.width = `${viewport.width}px`;
            this.overlayContainer.style.height = `${viewport.height}px`;
            this.container.replaceChildren(canvas, textLayerElement);
            this.stage.size({ width: viewport.width, height: viewport.height });
            this.clearRegions();

            const textItems = textContent.items.filter((item) => typeof item.str === "string");
            const hasText = textItems.some((item) => item.str.trim().length > 0);
            this.textLayerElement = textLayerElement;
            this.textItems = textItems;
            this.pageText = textItems.map((item) => item.str + (item.hasEOL ? "\n" : "")).join("");
            this.textItemOffsets = [];
            let textOffset = 0;
            for (const item of textItems) {
                this.textItemOffsets.push(textOffset);
                textOffset += item.str.length + (item.hasEOL ? 1 : 0);
            }
            this.hasText = hasText;
            this.ocrLayer = null;
            this.ocrSpans = [];
            this.ocrStatus = hasText ? "not-needed" : "loading";
            this.bindTextLayerSelection(textLayerElement);
            this.updatePointerEvents();

            this.emit("page-rendered", {
                pageNo,
                viewport,
                width: viewport.width,
                height: viewport.height,
                scale: this.scale,
                rotation: page.rotate,
                hasText,
                textItemCount: textItems.length
            });
            this.emit("text-layer-ready", {
                pageNo,
                hasText,
                itemCount: textItems.length,
                ocrStatus: this.ocrStatus,
                ocrSpanCount: 0
            });

            if (!hasText) {
                try {
                    await this.loadOcrLayer(sequence, pageNo, viewport);
                } catch (error) {
                    if (sequence === this.renderSequence) {
                        this.ocrStatus = "unavailable";
                        this.updatePointerEvents();
                        this.emit("text-layer-ready", {
                            pageNo,
                            hasText: false,
                            itemCount: 0,
                            ocrStatus: "unavailable",
                            ocrSpanCount: 0,
                            ocrError: error?.message || String(error)
                        });
                    }
                }
            }
            this.setTool(this.tool);
            renderOk = true;
        } catch (error) {
            renderError = error;
            throw error;
        } finally {
            const payload = { pageNo, renderId: sequence, ok: renderOk };
            if (renderError) {
                payload.error = renderError;
            }
            this.emit("render-finished", payload);
        }
    }

    canDrawOnOverlay() {
        return RECT_TOOLS.has(this.tool) || (this.tool === "text" && !this.hasText && this.ocrSpans.length === 0);
    }

    updatePointerEvents() {
        const canDraw = this.canDrawOnOverlay();
        this.overlayContainer.style.pointerEvents = canDraw ? "auto" : "none";
        this.overlayContainer.dataset.manualText = String(this.tool === "text" && canDraw);
        if (this.ocrLayer) {
            this.ocrLayer.dataset.active = String(this.tool === "text" && this.ocrSpans.length > 0);
        }
    }

    setTool(tool) {
        this.tool = typeof tool === "string" ? tool : "select";
        this.overlayContainer.dataset.tool = this.tool;
        this.updatePointerEvents();
        if (!this.canDrawOnOverlay()) {
            this.cancelDrawing();
        }
        this.emit("tool-changed", { tool: this.tool });
    }

    bindTextLayerSelection(textLayerElement) {
        const spans = [...textLayerElement.querySelectorAll("span")]
            .filter((span) => !span.querySelector("span"));
        let itemIndex = 0;
        for (const span of spans) {
            while (itemIndex < this.textItems.length && !this.textItems[itemIndex].str) {
                itemIndex += 1;
            }
            if (itemIndex >= this.textItems.length) {
                break;
            }
            const spanItemIndex = itemIndex;
            span.dataset.pdfTextIndex = String(spanItemIndex);
            span.addEventListener("click", () => {
                if (this.tool !== "text" || !this.hasText || !this.viewport) {
                    return;
                }
                const selection = window.getSelection();
                if (selection && !selection.isCollapsed && selection.toString().trim()) {
                    return;
                }
                const item = this.textItems[spanItemIndex];
                const rawText = typeof item?.str === "string" ? item.str : span.textContent || "";
                const text = rawText.trim();
                if (!text) {
                    return;
                }
                const leadingWhitespaceLength = rawText.length - rawText.trimStart().length;
                const charStart = this.textItemOffsets[spanItemIndex] + leadingWhitespaceLength;
                const spanRect = span.getBoundingClientRect();
                const containerRect = this.container.getBoundingClientRect();
                const left = spanRect.left - containerRect.left;
                const top = spanRect.top - containerRect.top;
                const right = spanRect.right - containerRect.left;
                const bottom = spanRect.bottom - containerRect.top;
                this.emit("text-selection", {
                    page_no: this.pageNo,
                    pageNo: this.pageNo,
                    text,
                    char_start: charStart,
                    char_end: charStart + text.length,
                    normalized_bbox: normalizedBbox(left, top, right, bottom, this.viewport),
                    normalizedBbox: normalizedBbox(left, top, right, bottom, this.viewport),
                    pdf_bbox: pdfBbox(left, top, right, bottom, this.viewport),
                    pdfBbox: pdfBbox(left, top, right, bottom, this.viewport),
                    viewport_bbox: [left, top, right, bottom],
                    rotation: this.viewport.rotation,
                    source_kind: "pdf_text"
                });
            });
            itemIndex += 1;
        }
        const capture = () => this.captureTextSelection(textLayerElement);
        textLayerElement.addEventListener("mouseup", capture);
        textLayerElement.addEventListener("keyup", capture);
    }

    charRangeForSelection(range) {
        const startSpan = closestTextSpan(range.startContainer, this.textLayerElement);
        const endSpan = closestTextSpan(range.endContainer, this.textLayerElement);
        if (startSpan && endSpan) {
            const startIndex = Number(startSpan.dataset.pdfTextIndex);
            const endIndex = Number(endSpan.dataset.pdfTextIndex);
            if (Number.isInteger(startIndex) && Number.isInteger(endIndex)) {
                const start = this.textItemOffsets[startIndex]
                    + offsetWithinTextSpan(range.startContainer, range.startOffset, startSpan);
                const end = this.textItemOffsets[endIndex]
                    + offsetWithinTextSpan(range.endContainer, range.endOffset, endSpan);
                return [Math.min(start, end), Math.max(start, end)];
            }
        }
        const start = textOffsetWithinTextLayer(this.textLayerElement, range.startContainer, range.startOffset);
        const end = textOffsetWithinTextLayer(this.textLayerElement, range.endContainer, range.endOffset);
        if (Number.isInteger(start) && Number.isInteger(end)) {
            return [Math.min(start, end), Math.max(start, end)];
        }
        return null;
    }

    captureTextSelection(textLayerElement) {
        if (this.tool !== "text" || !this.hasText || !this.viewport) {
            return;
        }
        const selection = window.getSelection();
        if (!selection || selection.rangeCount === 0 || selection.isCollapsed) {
            return;
        }
        const range = selection.getRangeAt(0);
        if (!textLayerElement.contains(range.commonAncestorContainer)) {
            return;
        }
        const rawText = selection.toString();
        const text = rawText.trim();
        if (!text) {
            return;
        }
        const [left, top, right, bottom] = rangeViewportBbox(range, this.container);
        const charRange = this.charRangeForSelection(range);
        if (!charRange) {
            return;
        }
        const [rangeStart, rangeEnd] = charRange;
        const leadingWhitespaceLength = rawText.length - rawText.trimStart().length;
        const trailingWhitespaceLength = rawText.length - rawText.trimEnd().length;
        const rangeLength = Math.max(0, rangeEnd - rangeStart);
        const trimRange = rangeLength === rawText.length;
        const maxCharStart = Math.max(0, this.pageText.length - text.length);
        const charStart = clamp(
            rangeStart + (trimRange ? leadingWhitespaceLength : 0),
            0,
            maxCharStart
        );
        const charEnd = clamp(
            Math.max(charStart + text.length, rangeEnd - (trimRange ? trailingWhitespaceLength : 0)),
            charStart + text.length,
            this.pageText.length
        );
        this.emit("text-selection", {
            page_no: this.pageNo,
            pageNo: this.pageNo,
            text,
            char_start: charStart,
            char_end: charEnd,
            normalized_bbox: normalizedBbox(left, top, right, bottom, this.viewport),
            normalizedBbox: normalizedBbox(left, top, right, bottom, this.viewport),
            pdf_bbox: pdfBbox(left, top, right, bottom, this.viewport),
            pdfBbox: pdfBbox(left, top, right, bottom, this.viewport),
            viewport_bbox: [left, top, right, bottom],
            rotation: this.viewport.rotation,
            source_kind: "pdf_text"
        });
    }

    async fetchPagePayload(pageNo) {
        let apiKey = "";
        try {
            apiKey = localStorage.getItem(API_KEY_STORAGE_KEY)?.trim() || "";
        } catch {
            // Keep the existing unauthenticated behavior when storage is unavailable.
        }
        const headers = apiKey ? { "X-API-Key": apiKey } : {};
        const response = await fetch(
            `/annotations/documents/${encodeURIComponent(this.documentId)}/pages/${pageNo}`,
            { headers }
        );
        if (!response.ok) {
            throw new Error(`页面文本接口返回 HTTP ${response.status}`);
        }
        return response.json();
    }

    async loadOcrLayer(sequence, pageNo, viewport) {
        const payload = await this.fetchPagePayload(pageNo);
        if (sequence !== this.renderSequence || pageNo !== this.pageNo) {
            return;
        }
        const spans = Array.isArray(payload.ocr_spans) ? payload.ocr_spans : [];
        this.ocrSpans = spans;
        this.ocrLayer = document.createElement("div");
        this.ocrLayer.className = "ocr-text-layer";
        this.ocrLayer.dataset.active = "false";
        this.ocrLayer.setAttribute("aria-label", `PDF 第 ${pageNo} 页 OCR 文本层`);

        const pageText = spans.map((span) => String(span.text || "")).join(" ");
        const offsets = [];
        let offset = 0;
        for (const span of spans) {
            offsets.push(offset);
            offset += String(span.text || "").length + 1;
        }

        spans.forEach((span, index) => {
            const bbox = Array.isArray(span.bbox) ? span.bbox : [];
            if (bbox.length < 4 || !bbox.every(Number.isFinite)) {
                return;
            }
            const width = Number(payload.width) || viewport.width;
            const height = Number(payload.height) || viewport.height;
            const normalized = [
                clamp(Number(bbox[0]) / width, 0, 1),
                clamp(Number(bbox[1]) / height, 0, 1),
                clamp(Number(bbox[2]) / width, 0, 1),
                clamp(Number(bbox[3]) / height, 0, 1)
            ];
            const left = normalized[0] * viewport.width;
            const top = normalized[1] * viewport.height;
            const right = normalized[2] * viewport.width;
            const bottom = normalized[3] * viewport.height;
            const confidence = Number(span.confidence);
            const button = document.createElement("button");
            button.type = "button";
            button.className = "ocr-text-span";
            button.dataset.ocrSpan = String(index);
            button.textContent = String(span.text || "");
            button.title = `${button.textContent} · OCR 置信度 ${Number.isFinite(confidence) ? confidence.toFixed(2) : "未知"}`;
            if (Number.isFinite(confidence) && confidence < 0.6) {
                button.classList.add("is-low-confidence");
            }
            Object.assign(button.style, {
                left: `${left}px`,
                top: `${top}px`,
                width: `${Math.max(1, right - left)}px`,
                height: `${Math.max(1, bottom - top)}px`
            });
            button.addEventListener("click", (event) => {
                if (this.tool !== "text") {
                    return;
                }
                event.preventDefault();
                event.stopPropagation();
                const rawText = String(span.text || "");
                const text = rawText.trim();
                if (!text) {
                    return;
                }
                const leadingWhitespaceLength = rawText.length - rawText.trimStart().length;
                const charStart = offsets[index] + leadingWhitespaceLength;
                this.emit("text-selection", {
                    page_no: pageNo,
                    pageNo,
                    text,
                    char_start: charStart,
                    char_end: charStart + text.length,
                    normalized_bbox: normalized,
                    normalizedBbox: normalized,
                    pdf_bbox: pdfBbox(left, top, right, bottom, viewport),
                    pdfBbox: pdfBbox(left, top, right, bottom, viewport),
                    viewport_bbox: [left, top, right, bottom],
                    rotation: viewport.rotation,
                    source_kind: "ocr",
                    confidence: Number.isFinite(confidence) ? confidence : null,
                    ocr_index: index,
                    ocr_page_text: pageText
                });
            });
            this.ocrLayer.append(button);
        });
        this.container.append(this.ocrLayer);
        this.ocrStatus = spans.length > 0 ? "ready" : "empty";
        this.updatePointerEvents();
        this.emit("ocr-layer-ready", {
            pageNo,
            spanCount: spans.length,
            status: this.ocrStatus
        });
        this.emit("text-layer-ready", {
            pageNo,
            hasText: false,
            itemCount: 0,
            ocrStatus: this.ocrStatus,
            ocrSpanCount: spans.length
        });
    }

    async setScale(scale) {
        const nextScale = clamp(Number(scale), MIN_SCALE, MAX_SCALE);
        if (!Number.isFinite(nextScale) || !this.pdf) {
            return;
        }
        this.scale = nextScale;
        await this.renderPage(this.pageNo);
    }

    async fitWidth(availableWidth) {
        if (!this.pdf || !Number.isFinite(availableWidth) || availableWidth <= 0) {
            return;
        }
        const pdf = this.pdf;
        const loadSequence = this.loadSequence;
        const pageNo = this.pageNo;
        const page = await pdf.getPage(pageNo);
        if (pdf !== this.pdf || loadSequence !== this.loadSequence || pageNo !== this.pageNo) {
            return;
        }
        const baseViewport = page.getViewport({ scale: 1 });
        await this.setScale(availableWidth / baseViewport.width);
    }

    clearRegions() {
        this.regions = [];
        this.layer.destroyChildren();
        this.layer.draw();
    }

    cancelActiveRender() {
        if (this.renderTask) {
            this.renderTask.cancel();
            this.renderTask = null;
        }
    }

    cancelDrawing() {
        if (this.drawing?.rect) {
            this.drawing.rect.destroy();
            this.drawing = null;
            this.layer.draw();
        }
    }

    clearPage() {
        this.cancelDrawing();
        this.page?.cleanup();
        this.container.replaceChildren();
        this.clearRegions();
        this.viewport = null;
        this.textLayer = null;
        this.textLayerElement = null;
        this.textItems = [];
        this.pageText = "";
        this.textItemOffsets = [];
        this.hasText = true;
        this.ocrLayer = null;
        this.ocrSpans = [];
        this.ocrStatus = "not-needed";
        this.page = null;
    }

    async destroyCurrentDocument() {
        const loadingTask = this.loadingTask;
        const pdf = this.pdf;
        this.loadingTask = null;
        this.pdf = null;
        if (loadingTask) {
            try {
                await loadingTask.destroy();
            } catch {
                // A failed or already-destroyed loading task has no cleanup left to do.
            }
        }
        if (pdf) {
            try {
                await pdf.destroy();
            } catch {
                // Keep load() usable after a prior document failed to initialise.
            }
        }
    }

    bindOverlayEvents() {
        this.stage.on("mousedown touchstart", (event) => {
            const target = event.target;
            const isTransformerPart = target?.className === "Transformer"
                || target?.getParent?.()?.className === "Transformer";
            if (!this.canDrawOnOverlay() || !this.viewport || event.evt.button > 0 || isTransformerPart) {
                return;
            }
            event.evt.preventDefault();
            const point = this.stage.getPointerPosition();
            if (!point) {
                return;
            }
            const start = {
                x: clamp(point.x, 0, this.viewport.width),
                y: clamp(point.y, 0, this.viewport.height)
            };
            const Konva = globalThis.Konva;
            const rect = new Konva.Rect({
                x: start.x,
                y: start.y,
                width: 0,
                height: 0,
                stroke: "#2563eb",
                strokeWidth: 1.5,
                dash: [5, 3],
                fill: "rgba(37, 99, 235, 0.12)",
                listening: false
            });
            this.layer.add(rect);
            this.drawing = { start, rect };
            this.layer.draw();
        });

        this.stage.on("mousemove touchmove", (event) => {
            if (!this.drawing || !this.viewport) {
                return;
            }
            event.evt.preventDefault();
            const point = this.stage.getPointerPosition();
            if (!point) {
                return;
            }
            const current = {
                x: clamp(point.x, 0, this.viewport.width),
                y: clamp(point.y, 0, this.viewport.height)
            };
            const { start, rect } = this.drawing;
            rect.setAttrs({
                x: Math.min(start.x, current.x),
                y: Math.min(start.y, current.y),
                width: Math.abs(current.x - start.x),
                height: Math.abs(current.y - start.y)
            });
            this.layer.draw();
        });

        const finishDrawing = () => {
            if (!this.drawing || !this.viewport) {
                return;
            }
            const { start, rect } = this.drawing;
            const end = {
                x: rect.x() + rect.width(),
                y: rect.y() + rect.height()
            };
            this.drawing = null;

            if (rect.width() < 3 || rect.height() < 3) {
                rect.destroy();
                this.layer.draw();
                return;
            }

            rect.setAttrs({ dash: [], strokeWidth: 1.5 });
            this.layer.draw();
            const left = rect.x();
            const top = rect.y();
            const right = left + rect.width();
            const bottom = top + rect.height();
            const normalizedBbox = [
                clamp(left / this.viewport.width, 0, 1),
                clamp(top / this.viewport.height, 0, 1),
                clamp(right / this.viewport.width, 0, 1),
                clamp(bottom / this.viewport.height, 0, 1)
            ];
            const pdfPointA = this.viewport.convertToPdfPoint(left, top);
            const pdfPointB = this.viewport.convertToPdfPoint(right, bottom);
            const pdfBbox = [
                Math.min(pdfPointA[0], pdfPointB[0]),
                Math.min(pdfPointA[1], pdfPointB[1]),
                Math.max(pdfPointA[0], pdfPointB[0]),
                Math.max(pdfPointA[1], pdfPointB[1])
            ];
            const region = {
                pageNo: this.pageNo,
                tool: this.tool,
                normalizedBbox,
                pdfBbox,
                viewportBbox: [left, top, right, bottom],
                rotation: this.viewport.rotation,
                start,
                end
            };
            this.regions.push(region);
            this.emit("region-created", region);
        };

        this.stage.on("mouseup touchend", finishDrawing);
        this.stage.on("mouseleave touchcancel", () => this.cancelDrawing());
    }

    destroy() {
        ++this.loadSequence;
        ++this.renderSequence;
        this.cancelActiveRender();
        this.cancelDrawing();
        this.stage.destroy();
        this.container.replaceChildren();
        this.overlayContainer.replaceChildren();
        this.handlers.clear();
        void this.destroyCurrentDocument();
    }
}
