import { PDFViewer } from "./pdf-viewer.js";
import { AnnotationCanvas } from "./annotation-canvas.js";
import { SpecimenCard } from "./specimen-card.js";
import { EvidencePopover } from "./evidence-popover.js";
import { LocalAnnotationStore, applyAnnotationEvent, replayAnnotationEvents } from "./local-state.js";
import { ExportPanel } from "./export-panel.js";
import { validateEvidencePayload, validateSpecimenCard, validateTextAnchor, validateGeoContextValues } from "./validation.js";
import { PERMIAN_TRIASSIC_STAGES } from "./stages.js";
import { specimenTaxonParts } from "./taxon.js";
import { buildSpecimenCopyPlan, copySpecimenData, resolveGeoContextValues } from "./specimen-copy.js";
import { buildEvidenceBackfillPatch } from "./evidence-backfill.js";
import { buildFigureDeletePlan } from "./figure-delete.js";
import { TableAnnotationPanel } from "./table-annotation-panel.js";
import { importAnnotatedZip } from "./zip-import.js";

const API_KEY_STORAGE_KEY = "rlpe.apiAccessKey";
const SESSION_DOCUMENT_KEY = "rlpe.annotationSessionDocument";
const RECT_TOOLS = new Set(["rect", "chart"]);
const SPECIMEN_CARD_CREATE_MAX_ATTEMPTS = 3;
const RETRYABLE_EVENT_HTTP_STATUSES = new Set([408, 425, 429]);
const NORMALIZED_BBOX_DUPLICATE_TOLERANCE = 1e-9;

const elements = {
    form: document.querySelector("#import-form"),
    fileInput: document.querySelector("#pdf-input"),
    importButton: document.querySelector("#import-button"),
    zipForm: document.querySelector("#zip-form"),
    zipFileInput: document.querySelector("#zip-input"),
    zipImportButton: document.querySelector("#zip-import-button"),
    zipImportStatus: document.querySelector("#zip-import-status"),
    documentTree: document.querySelector("#document-tree"),
    documentCount: document.querySelector("#document-count"),
    pageInput: document.querySelector("#page-input"),
    pageCount: document.querySelector("#page-count"),
    previousPage: document.querySelector("#previous-page"),
    nextPage: document.querySelector("#next-page"),
    zoomOut: document.querySelector("#zoom-out"),
    zoomIn: document.querySelector("#zoom-in"),
    zoomLevel: document.querySelector("#zoom-level"),
    fitWidth: document.querySelector("#fit-width"),
    pdfPage: document.querySelector("#pdf-page"),
    pdfViewport: document.querySelector("#pdf-viewport"),
    canvasHost: document.querySelector("#pdf-canvas-host"),
    overlay: document.querySelector("#pdf-overlay"),
    pdfEmpty: document.querySelector("#pdf-empty"),
    loading: document.querySelector("#pdf-loading"),
    loadingText: document.querySelector("#loading-text"),
    viewerStatus: document.querySelector("#viewer-status"),
    saveStatus: document.querySelector("#save-status"),
    reloadStaleButton: document.querySelector("#reload-stale-document"),
    toast: document.querySelector("#toast"),
    toolButtons: [...document.querySelectorAll("[data-tool]")],
    copySpecimenButton: document.querySelector("#copy-specimen-data"),
    deleteFigureButton: document.querySelector("#delete-figure-data"),
    exportButton: document.querySelector("#export-button"),
    tableAnnotationButton: document.querySelector("#table-annotation-button"),
    tableAnnotationPanel: document.querySelector("#table-annotation-panel"),
    validationStatus: document.querySelector("#validation-status"),
    evidenceButtons: [...document.querySelectorAll("[data-evidence-view]")],
    evidenceContent: document.querySelector("#evidence-content")
};

const evidenceCopy = {
    entities: {
        icon: "⌘",
        title: "未选择标本卡",
        body: "选择标本卡后，这里会显示分类、地质数据与证据的真实关联。"
    },
    relations: {
        icon: "⇄",
        title: "当前没有实体关系",
        body: "当前标本卡尚未关联其他实体。"
    },
    evidence: {
        icon: "▧",
        title: "当前没有证据条目",
        body: "当前标本卡尚未保存文本、区域或图表证据。"
    }
};

let viewer;
let annotationCanvas;
let specimenCard;
let evidencePopover;
let localStore;
let exportPanel;
let tableAnnotationPanel;
let validationIssues = [];
let saveStatusMessage = "自动保存：等待导入文档";
let saveStatusState = "info";
let geoContextBusy = false;
let copySpecimenBusyDocumentId = null;
let deleteFigureBusyDocumentId = null;
let syncReconcileScheduled = false;
let documentOperationToken = 0;
let currentDocument = null;
let currentPage = 1;
let currentTool = "select";
let currentPageHasText = true;
let isRendering = false;
let eventRenderActive = false;
let activeRenderId = null;
let promiseRenderCount = 0;
let promiseRenderGeneration = 0;
let renderSequence = 0;
let renderFallback = null;
let toastTimer = null;
let annotationState = createEmptyState();
let annotationStateReady = false;
const staleAnnotationDocuments = new Set();
const settledAnnotationDocuments = new Set();
const rejectionStatusDocuments = new Set();
const annotationRevisionFloors = new Map();
const annotationEventRecords = new Map();
let selectedSpecimenId = null;
let currentEvidenceView = "entities";
let eventQueue = Promise.resolve();
let textSelectionTimer = null;
let inputDraftsByDocument = new Map();
let inputDraftTimers = new Map();
let blockedInputDraftIds = new Set();
let inputDraftSyncQueue = Promise.resolve();
const inputDraftVersions = new Map();
let annotationMutationSequence = 0;
const INPUT_DRAFT_DEBOUNCE_MS = 800;

function beginDocumentOperation() {
    documentOperationToken += 1;
    return documentOperationToken;
}

function isCurrentDocumentOperation(operation) {
    return operation === documentOperationToken;
}

function isAnnotationStateStale(documentId = currentDocument?.documentId) {
    return Boolean(documentId && staleAnnotationDocuments.has(documentId));
}

function markAnnotationStateStale(documentId) {
    if (!documentId) return;
    settledAnnotationDocuments.delete(documentId);
    staleAnnotationDocuments.add(documentId);
    renderSaveStatus();
}

function noteAnnotationRevisionFloor(documentId, revision) {
    if (!documentId || !Number.isInteger(revision)) return;
    annotationRevisionFloors.set(documentId, Math.max(annotationRevisionFloors.get(documentId) || 0, revision));
}

function clearAnnotationRevisionFloorIfConfirmed(documentId, revision) {
    if ((annotationRevisionFloors.get(documentId) || 0) <= revision) {
        annotationRevisionFloors.delete(documentId);
    }
}

function createEmptyState(documentId = "") {
    return {
        document_id: documentId,
        revision: 0,
        specimen_cards: {},
        evidence: {},
        geo_contexts: {},
        regions: {},
        text_anchors: {}
    };
}

function dictionaryWithIds(value) {
    if (!value || typeof value !== "object" || Array.isArray(value)) {
        return {};
    }
    return Object.fromEntries(Object.entries(value).map(([id, item]) => [
        id,
        {
            ...(item && typeof item === "object" && !Array.isArray(item) ? item : {}),
            id
        }
    ]));
}

function normaliseState(payload, documentId) {
    if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
        throw new Error("标注状态响应不是 JSON 对象。");
    }
    if (payload.document_id !== documentId) {
        throw new Error("标注状态响应的 document_id 与当前文档不一致。");
    }
    if (!Number.isInteger(payload.revision) || payload.revision < 0) {
        throw new Error("标注状态响应缺少有效 revision。");
    }
    const state = {
        document_id: documentId,
        revision: payload.revision,
        specimen_cards: dictionaryWithIds(payload.specimen_cards),
        evidence: dictionaryWithIds(payload.evidence),
        geo_contexts: dictionaryWithIds(payload.geo_contexts),
        regions: dictionaryWithIds(payload.regions),
        text_anchors: dictionaryWithIds(payload.text_anchors)
    };
    for (const card of Object.values(state.specimen_cards)) {
        const [family, genus, species] = specimenTaxonParts(card);
        card.family = family;
        card.genus = genus;
        card.species = species;
        card.figure_label = card.figure_label || card.figure_id || "";
        card.specimen_number = card.specimen_number || card.panel_id || "";
    }
    return state;
}

function getApiAccessKey() {
    try {
        return localStorage.getItem(API_KEY_STORAGE_KEY)?.trim() || "";
    } catch {
        return "";
    }
}

async function annotationApiFetch(url, options = {}) {
    const headers = new Headers(options.headers || {});
    const apiKey = getApiAccessKey();
    if (apiKey) {
        headers.set("X-API-Key", apiKey);
    }
    return fetch(url, { ...options, headers });
}

async function responseErrorDetail(response) {
    const text = await response.text().catch(() => "");
    if (!text) {
        return "";
    }
    try {
        const payload = JSON.parse(text);
        return typeof payload.detail === "string" ? payload.detail : text;
    } catch {
        return text;
    }
}

function createId(prefix) {
    const uuid = globalThis.crypto?.randomUUID?.();
    const suffix = uuid || `${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
    return `${prefix}_${suffix}`;
}

function pageIdFor(pageNo) {
    return `p${pageNo}`;
}

function pageNoFromId(pageId) {
    const match = typeof pageId === "string" ? pageId.match(/^p(\d+)$/) : null;
    return match ? Number(match[1]) : null;
}

function buildRegionPayload(region) {
    const [x1, y1, x2, y2] = region.normalizedBbox;
    return {
        page_id: pageIdFor(region.pageNo),
        geometry_type: "rectangle",
        geometry_json: {
            type: "rectangle",
            x: x1,
            y: y1,
            width: x2 - x1,
            height: y2 - y1,
            viewport_bbox: region.viewportBbox,
            rotation: region.rotation
        },
        normalized_bbox: region.normalizedBbox,
        pdf_bbox: region.pdfBbox
    };
}

function evidencePageNo(evidence) {
    const anchor = annotationState.text_anchors[evidence.text_anchor_id];
    const region = annotationState.regions[evidence.region_id];
    return pageNoFromId(anchor?.page_id || region?.page_id);
}

function evidenceTextSummary(evidence) {
    const anchor = annotationState.text_anchors[evidence.text_anchor_id];
    const value = evidence.value_json;
    const text = anchor?.text
        || evidence.source_note
        || (typeof value === "string" ? value : value === undefined || value === null ? "" : JSON.stringify(value));
    const normalized = String(text).replace(/\s+/g, " ").trim();
    return normalized.length > 96 ? `${normalized.slice(0, 93)}…` : normalized;
}

function readSessionDocument() {
    try {
        const saved = JSON.parse(sessionStorage.getItem(SESSION_DOCUMENT_KEY) || "null");
        if (!saved || typeof saved.documentId !== "string" || !saved.documentId) {
            return null;
        }
        return saved;
    } catch {
        return null;
    }
}

function saveSessionDocument(document) {
    try {
        sessionStorage.setItem(SESSION_DOCUMENT_KEY, JSON.stringify(document));
    } catch {
        // The workspace still works when session storage is unavailable.
    }
}

function clearSessionDocument() {
    try {
        sessionStorage.removeItem(SESSION_DOCUMENT_KEY);
    } catch {
        // Nothing to clear when session storage is unavailable.
    }
}

function showToast(message, kind = "info") {
    window.clearTimeout(toastTimer);
    elements.toast.textContent = message;
    elements.toast.dataset.kind = kind;
    elements.toast.hidden = false;
    toastTimer = window.setTimeout(() => {
        elements.toast.hidden = true;
    }, kind === "error" ? 7000 : 4200);
}

function setViewerStatus(message) {
    elements.viewerStatus.textContent = message;
}

function setSaveStatus(message, state = "info") {
    if (state === "saved"
        && localStore
        && localStore.status() !== "saved"
        && !settledAnnotationDocuments.has(currentDocument?.documentId)) {
        state = localStore.status() === "offline" ? "offline" : "error";
        message = state === "offline"
            ? "自动保存：离线，修改已保存到本地待同步"
            : "自动保存：同步尚未完成，请检查状态";
    }
    saveStatusMessage = message;
    saveStatusState = state;
    renderSaveStatus();
}

function renderSaveStatus() {
    const suffix = validationIssues.length > 0 ? ` · ${validationIssues.length} 个错误` : "";
    elements.saveStatus.textContent = `${saveStatusMessage}${suffix}`;
    elements.saveStatus.dataset.state = saveStatusState;
    if (elements.reloadStaleButton) {
        elements.reloadStaleButton.hidden = !isAnnotationStateStale();
    }
    if (elements.validationStatus) {
        elements.validationStatus.textContent = `${validationIssues.length} 个错误`;
        elements.validationStatus.dataset.state = validationIssues.length > 0 ? "error" : "ok";
    }
}

function setLoading(isLoading, message = "正在准备 PDF…") {
    elements.loadingText.textContent = message;
    elements.loading.hidden = !isLoading;
}

function syncOverlayToolState() {
    const canDraw = Boolean(currentDocument) && !isRendering && !renderFallback
        && (RECT_TOOLS.has(currentTool) || viewer?.canDrawOnOverlay());
    const canResize = Boolean(currentDocument) && !isRendering && !renderFallback
        && currentTool === "select" && annotationCanvas?.hasActiveTransformer();
    elements.overlay.style.pointerEvents = canDraw || canResize ? "auto" : "none";
}

function refreshRenderState() {
    isRendering = eventRenderActive || promiseRenderCount > 0;
    updatePageControls();
}

function beginPromiseRender() {
    const generation = promiseRenderGeneration;
    promiseRenderCount += 1;
    refreshRenderState();
    return generation;
}

function endPromiseRender(generation) {
    if (generation !== promiseRenderGeneration) {
        return;
    }
    promiseRenderCount = Math.max(0, promiseRenderCount - 1);
    refreshRenderState();
}

function resetRenderState() {
    if (currentDocument?.documentId) cleanupConfirmedEventRecords(currentDocument.documentId);
    if (textSelectionTimer) {
        clearTimeout(textSelectionTimer);
        textSelectionTimer = null;
    }
    promiseRenderGeneration += 1;
    promiseRenderCount = 0;
    eventRenderActive = false;
    activeRenderId = null;
    renderSequence += 1;
    clearPageRenderFallback();
    refreshRenderState();
}

function handleRenderStarted({ renderId } = {}) {
    if (!Number.isInteger(renderId)) {
        return;
    }
    activeRenderId = renderId;
    eventRenderActive = true;
    refreshRenderState();
}

function handleRenderFinished({ renderId } = {}) {
    if (!Number.isInteger(renderId) || renderId !== activeRenderId) {
        return;
    }
    activeRenderId = null;
    eventRenderActive = false;
    refreshRenderState();
}

function updatePageControls() {
    const pageCount = currentDocument?.pageCount || 0;
    const hasDocument = pageCount > 0;
    const controlsDisabled = !hasDocument || isRendering;
    elements.pageInput.disabled = controlsDisabled;
    elements.pageInput.max = String(pageCount || 1);
    elements.pageInput.value = String(currentPage);
    elements.pageCount.textContent = hasDocument ? String(pageCount) : "—";
    elements.previousPage.disabled = controlsDisabled || currentPage <= 1;
    elements.nextPage.disabled = controlsDisabled || currentPage >= pageCount;
    elements.zoomOut.disabled = controlsDisabled || Boolean(renderFallback);
    elements.zoomIn.disabled = controlsDisabled || Boolean(renderFallback);
    elements.fitWidth.disabled = controlsDisabled || Boolean(renderFallback);
    const pageSelect = document.querySelector("#page-select");
    if (pageSelect) {
        pageSelect.disabled = controlsDisabled;
    }
    elements.zoomLevel.textContent = `${Math.round((viewer?.scale || 1.5) * 100)}%`;
    for (const button of elements.toolButtons) {
        button.disabled = controlsDisabled || Boolean(renderFallback);
    }
    syncOverlayToolState();
}

function createEmptyTree() {
    const empty = document.createElement("div");
    empty.className = "empty-state compact";
    empty.innerHTML = `
        <span class="empty-icon" aria-hidden="true">PDF</span>
        <strong>尚未导入文档</strong>
        <p>从顶部选择 PDF。文件只进入独立标注库，不触发 RLPE 处理流水线。</p>
    `;
    return empty;
}

function specimenCardsForPage() {
    const pageId = pageIdFor(currentPage);
    return Object.entries(annotationState.specimen_cards)
        .filter(([, card]) => card.page_id === pageId || card.pageNo === currentPage);
}

function specimenPageNo(card) {
    const match = /^p(\d+)$/.exec(card?.page_id || "");
    if (match) {
        return Number(match[1]);
    }
    return Number.isInteger(card?.pageNo) ? card.pageNo : null;
}

function specimenCardsForDocument() {
    return Object.entries(annotationState.specimen_cards).sort(([, left], [, right]) => {
        const leftPage = specimenPageNo(left) || Number.MAX_SAFE_INTEGER;
        const rightPage = specimenPageNo(right) || Number.MAX_SAFE_INTEGER;
        return leftPage - rightPage;
    });
}

function specimenLabel(cardId) {
    const storedCard = annotationState.specimen_cards[cardId];
    const card = storedCard ? withInputDrafts(storedCard) : null;
    const genus = String(card?.genus || "").trim();
    const species = String(card?.species || "").trim();
    const taxon = [genus, species].filter(Boolean).join(" ");
    if (taxon) {
        return taxon;
    }
    const rawFigure = String(card?.figure_label || "").trim();
    const rawNumber = String(card?.specimen_number ?? "").trim();
    if (!rawFigure && !rawNumber) {
        return "未命名 未命名";
    }
    const figure = rawFigure.replace(/^(?:figure|fig\.?|plate|pl\.?)\s*/i, "").trim() || "未命名";
    return `图版${figure} 序号${rawNumber || "未命名"}`;
}

function normalizedBboxesEqual(left, right) {
    if (!Array.isArray(left) || !Array.isArray(right) || left.length < 4 || right.length < 4) {
        return false;
    }
    return left.slice(0, 4).every((value, index) => (
        typeof value === "number"
        && Number.isFinite(value)
        && typeof right[index] === "number"
        && Number.isFinite(right[index])
        && Math.abs(value - right[index]) <= NORMALIZED_BBOX_DUPLICATE_TOLERANCE
    ));
}

function findDuplicateSpecimen(session, region) {
    const targetBbox = region?.normalizedBbox || region?.normalized_bbox;
    const pageId = pageIdFor(region.pageNo);
    return Object.entries(session.state.specimen_cards).find(([, card]) => {
        if (card.page_id !== pageId && card.pageNo !== region.pageNo) {
            return false;
        }
        const existingRegion = session.state.regions[card.region_id];
        return normalizedBboxesEqual(existingRegion?.normalized_bbox, targetBbox);
    }) || null;
}

function chooseDuplicateSpecimenAction(cardId, normalizedBbox) {
    return new Promise((resolve) => {
        const dialog = document.createElement("dialog");
        dialog.className = "batch-dialog";
        dialog.setAttribute("role", "dialog");
        dialog.setAttribute("aria-modal", "true");
        dialog.setAttribute("aria-labelledby", "duplicate-specimen-dialog-title");

        const title = document.createElement("h2");
        title.id = "duplicate-specimen-dialog-title";
        title.textContent = "同一区域已有标本";

        const existing = document.createElement("p");
        existing.className = "batch-impact";
        existing.textContent = `已有标本：${specimenLabel(cardId)}`;

        const detail = document.createElement("p");
        detail.className = "batch-impact";
        detail.textContent = `normalized_bbox：[${normalizedBbox.map((value) => value.toFixed(12)).join(", ")}]。合并不会创建新区域或标本卡。`;

        const actions = document.createElement("div");
        actions.className = "dialog-actions";
        const cancel = document.createElement("button");
        cancel.type = "button";
        cancel.className = "button";
        cancel.textContent = "取消";
        const keep = document.createElement("button");
        keep.type = "button";
        keep.className = "button";
        keep.textContent = "保留为新标本";
        const merge = document.createElement("button");
        merge.type = "button";
        merge.className = "button button-primary";
        merge.textContent = "合并到已有标本";
        actions.append(cancel, keep, merge);

        const form = document.createElement("form");
        form.className = "batch-dialog-form";
        form.append(actions);
        dialog.append(title, existing, detail, form);
        document.body.append(dialog);

        let settled = false;
        const finish = (action) => {
            if (settled) {
                return;
            }
            settled = true;
            if (dialog.open) {
                dialog.close();
            }
            resolve(action);
        };
        cancel.addEventListener("click", () => finish(null));
        keep.addEventListener("click", () => finish("keep"));
        merge.addEventListener("click", () => finish("merge"));
        dialog.addEventListener("cancel", (event) => {
            event.preventDefault();
            finish(null);
        });
        dialog.addEventListener("close", () => {
            finish(null);
            dialog.remove();
        });

        if (typeof dialog.showModal === "function") {
            dialog.showModal();
        } else {
            dialog.setAttribute("open", "");
        }
        cancel.focus();
    });
}

function selectMergedSpecimen(session, cardId) {
    if (!isCurrentDocumentSession(session) || !session.state.specimen_cards[cardId]) {
        return false;
    }
    selectedSpecimenId = cardId;
    renderAnnotationState();
    return true;
}

function ensureSelectionForCurrentPage() {
    const selectedExists = Boolean(
        selectedSpecimenId && Object.hasOwn(annotationState.specimen_cards, selectedSpecimenId)
    );
    if (selectedExists) {
        return;
    }
    const cards = specimenCardsForPage();
    selectedSpecimenId = cards[0]?.[0] || specimenCardsForDocument()[0]?.[0] || null;
}

function renderDocumentTree() {
    elements.documentTree.replaceChildren();
    elements.documentCount.textContent = currentDocument ? "1" : "0";
    if (!currentDocument) {
        elements.documentTree.append(createEmptyTree());
        return;
    }

    const article = document.createElement("article");
    article.className = "tree-document";

    const header = document.createElement("div");
    header.className = "tree-document-header";
    const icon = document.createElement("span");
    icon.className = "document-icon";
    icon.textContent = "PDF";
    const title = document.createElement("div");
    title.className = "tree-document-title";
    const displayName = currentDocument.title || currentDocument.filename;
    const filename = document.createElement("strong");
    filename.textContent = displayName;
    filename.title = `${displayName} · ${currentDocument.documentId}`;
    const meta = document.createElement("small");
    meta.textContent = `${currentDocument.pageCount} 页`;
    title.append(filename, meta);
    header.append(icon, title);

    const pagesSection = document.createElement("div");
    pagesSection.className = "tree-section";
    const pagesLabel = document.createElement("label");
    pagesLabel.className = "tree-section-label";
    pagesLabel.htmlFor = "page-select";
    pagesLabel.textContent = "页面";
    const pageSelect = document.createElement("select");
    pageSelect.id = "page-select";
    pageSelect.className = "page-select";
    for (let pageNo = 1; pageNo <= currentDocument.pageCount; pageNo += 1) {
        pageSelect.add(new Option(`第 ${pageNo} 页`, String(pageNo), false, pageNo === currentPage));
    }
    pageSelect.addEventListener("change", () => {
        void renderPage(Number(pageSelect.value));
    });
    pagesSection.append(pagesLabel, pageSelect);

    const specimensSection = document.createElement("div");
    specimensSection.className = "tree-section";
    const specimensLabel = document.createElement("span");
    specimensLabel.className = "tree-section-label";
    specimensLabel.textContent = "文档标本";
    specimensSection.append(specimensLabel);

    const cards = specimenCardsForDocument();
    if (!annotationStateReady) {
        const empty = document.createElement("div");
        empty.className = "tree-empty";
        empty.textContent = "标本状态尚未加载，暂时无法保存。";
        specimensSection.append(empty);
    } else if (cards.length === 0) {
        const empty = document.createElement("div");
        empty.className = "tree-empty";
        empty.textContent = "尚未创建标本卡。使用“框选”工具创建。";
        specimensSection.append(empty);
    } else {
        for (const [cardId, card] of cards) {
            const row = document.createElement("div");
            row.className = "specimen-tree-row";
            const button = document.createElement("button");
            button.type = "button";
            button.className = "tool-button specimen-tree-button";
            button.dataset.specimenId = cardId;
            const pageNo = specimenPageNo(card);
            button.textContent = specimenLabel(cardId);
            button.title = `${specimenLabel(cardId)}${pageNo ? ` · 第 ${pageNo} 页` : ""}`;
            const active = cardId === selectedSpecimenId;
            button.classList.toggle("is-active", active);
            button.setAttribute("aria-pressed", String(active));
            button.addEventListener("click", () => {
                if (pageNo && pageNo !== currentPage) {
                    void renderPage(pageNo).then((rendered) => {
                        if (rendered) {
                            selectSpecimen(cardId);
                        }
                    });
                    return;
                }
                selectSpecimen(cardId);
            });
            const pageBadge = document.createElement("span");
            pageBadge.className = "specimen-tree-page";
            pageBadge.textContent = pageNo ? `第 ${pageNo} 页` : "页码未知";
            row.append(button, pageBadge);
            specimensSection.append(row);
        }
    }

    article.append(header, pagesSection, specimensSection);
    elements.documentTree.append(article);
}

function relatedEvidence() {
    if (!selectedSpecimenId) {
        return [];
    }
    return Object.values(annotationState.evidence)
        .filter((item) => item.specimen_id === selectedSpecimenId);
}

function confirmAction({ title, message, confirmLabel = "确认", cancelLabel = "取消" }) {
    return new Promise((resolve) => {
        const dialog = document.createElement("dialog");
        dialog.className = "confirm-dialog";
        dialog.setAttribute("role", "dialog");
        dialog.setAttribute("aria-modal", "true");
        dialog.setAttribute("aria-label", title);
        const heading = document.createElement("h2");
        heading.textContent = title;
        const body = document.createElement("p");
        body.textContent = message;
        const actions = document.createElement("div");
        actions.className = "dialog-actions";
        const cancel = document.createElement("button");
        cancel.type = "button";
        cancel.className = "button";
        cancel.textContent = cancelLabel;
        const confirm = document.createElement("button");
        confirm.type = "button";
        confirm.className = "button button-primary";
        confirm.textContent = confirmLabel;
        actions.append(cancel, confirm);
        dialog.append(heading, body, actions);
        let settled = false;
        const finish = (value) => {
            if (settled) return;
            settled = true;
            if (dialog.open && typeof dialog.close === "function") dialog.close();
            dialog.remove();
            resolve(value);
        };
        cancel.addEventListener("click", () => finish(false));
        confirm.addEventListener("click", () => finish(true));
        dialog.addEventListener("cancel", (event) => {
            event.preventDefault();
            finish(false);
        });
        dialog.addEventListener("close", () => finish(false));
        document.body.append(dialog);
        if (typeof dialog.showModal === "function") {
            dialog.showModal();
        } else {
            dialog.setAttribute("open", "");
        }
        confirm.focus();
    });
}

function updateCopySpecimenButton() {
    const button = elements.copySpecimenButton;
    if (!button) return;
    const cards = annotationStateReady ? Object.keys(annotationState.specimen_cards) : [];
    const hasTarget = Boolean(selectedSpecimenId) && Object.hasOwn(annotationState.specimen_cards, selectedSpecimenId);
    const busy = copySpecimenBusyDocumentId === currentDocument?.documentId;
    button.disabled = busy || !hasTarget || cards.length < 2;
    button.title = busy
        ? "正在同步输入草稿或复制标本数据…"
        : button.disabled
            ? "至少需要两张标本卡，并先选中目标标本"
            : "从同文档其他标本复制分类、地质与证据";
    updateDeleteFigureButton();
}

function updateDeleteFigureButton() {
    const button = elements.deleteFigureButton;
    if (!button) return;
    const card = selectedSpecimenId ? annotationState.specimen_cards[selectedSpecimenId] : null;
    const busy = deleteFigureBusyDocumentId === currentDocument?.documentId;
    button.disabled = busy || !card || !String(card.figure_label || "").trim();
    button.title = busy
        ? "正在删除当前图版…"
        : button.disabled
            ? "先选中一张标本卡"
            : "删除当前图版的全部标本、证据及孤立依赖";
}

function copyInputDraftsForSpecimens(session, specimenIds) {
    const ids = new Set(specimenIds);
    const contextIds = new Set();
    for (const specimenId of ids) {
        const contextId = session.state.specimen_cards[specimenId]?.geo_context_id;
        if (contextId) contextIds.add(contextId);
    }
    return [...inputDraftsForDocument(session.document.documentId).values()].filter((draft) =>
        !blockedInputDraftIds.has(draft.draft_id)
        && ((draft.aggregate_type === "specimen_card" && ids.has(draft.aggregate_id))
            || (draft.aggregate_type === "geo_context" && contextIds.has(draft.aggregate_id)))
    );
}

async function flushCopyInputDrafts(session, specimenIds) {
    if (!isCurrentDocumentSession(session)) {
        throw new Error("文档会话已改变，无法复制。");
    }
    const drafts = copyInputDraftsForSpecimens(session, specimenIds);
    for (const draft of drafts) {
        if (!isCurrentDocumentSession(session)) {
            throw new Error("文档会话已改变，无法复制。");
        }
        const current = inputDraftsForDocument(session.document.documentId).get(draft.draft_id);
        if (!isSameInputDraft(current, draft) || blockedInputDraftIds.has(current.draft_id)) continue;
        cancelInputDraftTimer(current.draft_id);
        await enqueueInputDraftSync(current);
        if (!isCurrentDocumentSession(session)) {
            throw new Error("文档会话已改变，无法复制。");
        }
        if (blockedInputDraftIds.has(current.draft_id)) {
            throw new Error("输入草稿同步失败，请稍后重试。");
        }
        const latest = inputDraftsForDocument(session.document.documentId).get(current.draft_id);
        if (!latest) continue;
        if (!isSameInputDraft(latest, current)) {
            throw new Error("输入草稿在同步期间发生变化，请重试。");
        }
        if (!draftMatchesState(session.state, latest)) {
            throw new Error("输入草稿尚未同步到标注状态，请稍后重试。");
        }
        await clearInputDraftIfUnchanged(latest, { strict: true });
    }
    if (copyInputDraftsForSpecimens(session, specimenIds).length > 0) {
        throw new Error("输入草稿尚未同步到标注状态，请稍后重试。");
    }
}

function finishCopySpecimenBusy(documentId) {
    if (copySpecimenBusyDocumentId === documentId) {
        copySpecimenBusyDocumentId = null;
    }
    updateCopySpecimenButton();
}

function openCopySpecimenDialog() {
    const session = captureDocumentSession();
    if (!currentDocument || !session?.ready || !isCurrentDocumentSession(session)) {
        showToast("请先打开文档并等待标注状态加载。", "error");
        return;
    }
    const documentId = session.document.documentId;
    const targetId = selectedSpecimenId;
    const target = targetId ? session.state.specimen_cards[targetId] : null;
    if (!target) {
        showToast("请先选择目标标本卡。", "error");
        return;
    }
    const sourceIds = Object.keys(session.state.specimen_cards)
        .filter((id) => id !== targetId)
        .sort((left, right) => specimenLabel(left).localeCompare(specimenLabel(right)));
    if (sourceIds.length === 0) {
        showToast("当前文档没有其他标本卡可复制。", "error");
        return;
    }

    const dialog = document.createElement("dialog");
    dialog.className = "copy-specimen-dialog";
    dialog.setAttribute("role", "dialog");
    dialog.setAttribute("aria-modal", "true");
    dialog.setAttribute("aria-label", "从其他标本复制");
    const title = document.createElement("h2");
    title.textContent = "从其他标本复制";
    const hint = document.createElement("p");
    hint.textContent = `目标：${specimenLabel(targetId)}。复制科/属/种、全部地质字段和证据条目；不复制图版、序号与图像核验状态。`;
    const list = document.createElement("fieldset");
    list.className = "copy-source-list";
    const legend = document.createElement("legend");
    legend.textContent = "选择源标本";
    list.append(legend);
    const preview = document.createElement("div");
    preview.className = "copy-preview";
    preview.setAttribute("aria-live", "polite");
    const warning = document.createElement("p");
    warning.className = "copy-warning";
    warning.hidden = true;
    const actions = document.createElement("div");
    actions.className = "dialog-actions";
    const cancel = document.createElement("button");
    cancel.type = "button";
    cancel.className = "button";
    cancel.textContent = "取消";
    const confirm = document.createElement("button");
    confirm.type = "button";
    confirm.className = "button button-primary";
    confirm.textContent = "复制";
    confirm.disabled = true;
    actions.append(cancel, confirm);
    dialog.append(title, hint, list, preview, warning, actions);
    document.body.append(dialog);

    let dialogClosed = false;
    let previewRequest = 0;
    const sourceTextById = new Map();
    const radios = [];
    for (const sourceId of sourceIds) {
        const card = session.state.specimen_cards[sourceId];
        const label = document.createElement("label");
        const radio = document.createElement("input");
        radio.type = "radio";
        radio.name = "copy-source-specimen";
        radio.value = sourceId;
        const text = document.createElement("span");
        const taxon = specimenTaxonParts(card).filter((value) => typeof value === "string" && value.trim()).join(" ");
        const hasGenusOrSpecies = [card.genus, card.species].some((value) => String(value || "").trim());
        text.textContent = taxon && !hasGenusOrSpecies ? `${specimenLabel(sourceId)} · ${taxon}` : specimenLabel(sourceId);
        label.append(radio, text);
        list.append(label);
        radios.push(radio);
        sourceTextById.set(sourceId, text);
    }

    const updatePreview = async () => {
        const request = ++previewRequest;
        const selected = radios.find((radio) => radio.checked);
        confirm.disabled = true;
        if (!selected) {
            preview.replaceChildren();
            warning.hidden = true;
            return;
        }
        preview.textContent = "正在同步输入草稿…";
        warning.hidden = true;
        try {
            await flushCopyInputDrafts(session, [selected.value, targetId]);
            if (dialogClosed || request !== previewRequest || !isCurrentDocumentSession(session)) return;
            const plan = buildSpecimenCopyPlan(session.state, selected.value, targetId);
            const sourceCard = session.state.specimen_cards[selected.value];
            const sourceTaxon = specimenTaxonParts(sourceCard)
                .filter((value) => typeof value === "string" && value.trim())
                .join(" ");
            sourceTextById.get(selected.value).textContent = sourceTaxon
                ? `${specimenLabel(selected.value)} · ${sourceTaxon}`
                : specimenLabel(selected.value);
            const lines = [
                `科/属/种：${plan.cardPatch.family || "（空）"} / ${plan.cardPatch.genus || "（空）"} / ${plan.cardPatch.species || "（空）"}`,
                `地质字段：${plan.summary.geoFieldCount} 项`,
                `证据条目：新增 ${plan.summary.evidenceCount} 条`
            ];
            preview.replaceChildren(...lines.map((line) => {
                const paragraph = document.createElement("p");
                paragraph.textContent = line;
                return paragraph;
            }));
            warning.hidden = !plan.summary.targetHasContent;
            warning.textContent = plan.summary.targetHasContent
                ? "目标已有内容：确认后将覆盖目标已填的分类与地质字段，证据追加到目标。"
                : "";
            confirm.disabled = false;
        } catch (error) {
            if (dialogClosed || request !== previewRequest || !isCurrentDocumentSession(session)) return;
            preview.textContent = `无法复制：${error.message}`;
            warning.hidden = true;
        }
    };
    for (const radio of radios) {
        radio.addEventListener("change", () => void updatePreview());
    }

    const close = () => {
        if (dialogClosed) return;
        dialogClosed = true;
        previewRequest += 1;
        if (dialog.open && typeof dialog.close === "function") dialog.close();
        dialog.remove();
    };
    cancel.addEventListener("click", close);
    dialog.addEventListener("cancel", (event) => {
        event.preventDefault();
        close();
    });
    dialog.addEventListener("close", () => dialog.remove());
    confirm.addEventListener("click", async () => {
        const selected = radios.find((radio) => radio.checked);
        if (!selected || confirm.disabled) return;
        const copySession = captureDocumentSession();
        if (!copySession?.ready
            || copySession.document.documentId !== documentId
            || !isCurrentDocumentSession(copySession)) {
            showToast("标注状态尚未加载，无法复制。", "error");
            close();
            return;
        }
        if (copySpecimenBusyDocumentId === copySession.document.documentId) return;
        copySpecimenBusyDocumentId = documentId;
        updateCopySpecimenButton();
        confirm.disabled = true;
        confirm.textContent = "正在同步草稿…";
        try {
            await flushCopyInputDrafts(copySession, [selected.value, targetId]);
        } catch (error) {
            if (!dialogClosed && isCurrentDocumentSession(copySession)) {
                preview.textContent = `无法复制：${error.message}`;
                warning.hidden = true;
                confirm.disabled = false;
                confirm.textContent = "复制";
            }
            finishCopySpecimenBusy(documentId);
            return;
        }
        if (dialogClosed || !isCurrentDocumentSession(copySession)) {
            finishCopySpecimenBusy(documentId);
            return;
        }
        close();
        setGeoContextBusy(true);
        setSaveStatus("自动保存：正在复制标本数据…", "saving");
        try {
            await runExclusive(() => copySpecimenData({
                state: copySession.state,
                sourceId: selected.value,
                targetId,
                sendEvent: (event) => sendPrebuiltAnnotationEvent(copySession, event),
                createId
            }));
            if (!isCurrentDocumentSession(copySession)) return;
            renderAnnotationState();
            if (hasBlockingSyncDiagnostic(copySession.document.documentId)) {
                setSaveStatus("自动保存：复制已保留；同批同步仍需核对", "error");
            } else if (!canClaimAnnotationSaved(copySession.document.documentId)) {
                setSaveStatus("自动保存：复制已保存在本地待同步", "offline");
            } else {
                setSaveStatus(`自动保存：已复制标本数据（revision ${copySession.state.revision}）`, "saved");
                showToast(`已从 ${specimenLabel(selected.value)} 复制到 ${specimenLabel(targetId)}。`, "success");
            }
        } catch (error) {
            console.error("Specimen copy failed", error);
            updateSessionRevisionFromError(copySession, error);
            if (isCurrentDocumentSession(copySession)) {
                renderAnnotationState();
                setSaveStatus("自动保存：复制失败", "error");
                showToast(`复制失败：${error.message}`, "error");
            }
        } finally {
            if (isCurrentDocumentSession(copySession)) {
                setGeoContextBusy(false);
            }
            finishCopySpecimenBusy(documentId);
        }
    });
    if (typeof dialog.showModal === "function") {
        dialog.showModal();
    } else {
        dialog.setAttribute("open", "");
    }
    radios[0]?.focus();
}

function renderSelectedSpecimen() {
    const card = selectedSpecimenId ? annotationState.specimen_cards[selectedSpecimenId] : null;
    updateCopySpecimenButton();
    if (!card) {
        specimenCard.render(null);
        return;
    }
    specimenCard.render({
        ...withInputDrafts(card),
        evidence: relatedEvidence()
    });
}

function populateStageOptions() {
    const select = document.querySelector("#geo-stage");
    if (!select) return;
    const placeholder = document.createElement("option");
    placeholder.value = "";
    placeholder.textContent = "未指定";
    select.replaceChildren(placeholder);
    for (const period of [...new Set(PERMIAN_TRIASSIC_STAGES.map((stage) => stage.period))]) {
        const group = document.createElement("optgroup");
        group.label = period;
        for (const stage of PERMIAN_TRIASSIC_STAGES.filter((item) => item.period === period)) {
            const option = document.createElement("option");
            option.value = stage.label;
            option.textContent = stage.label;
            group.append(option);
        }
        select.append(group);
    }
}

const GEO_CONTEXT_FIELDS = Object.freeze({
    geo_formation: "formation",
    geo_member: "member",
    geo_bed: "bed",
    geo_sample: "sample",
    geo_country: "country",
    geo_region: "region",
    geo_longitude: "longitude",
    geo_latitude: "latitude",
    geo_stage: "stage",
    geo_notes: "notes"
});

function inputDraftsForDocument(documentId) {
    if (!inputDraftsByDocument.has(documentId)) inputDraftsByDocument.set(documentId, new Map());
    return inputDraftsByDocument.get(documentId);
}

function normaliseGeoInputValue(inputName, value) {
    if ((inputName === "geo_longitude" || inputName === "geo_latitude") && typeof value === "string") {
        const trimmed = value.trim();
        if (!trimmed) return "";
        const number = Number(trimmed);
        return Number.isFinite(number) ? number : value;
    }
    return value;
}

function createInputDraft(cardId, field, value, card, source) {
    const session = captureDocumentSession();
    if (!session?.ready || !card || card.id !== cardId) return null;
    const documentId = session.document.documentId;
    let aggregateType = "specimen_card";
    let aggregateId = cardId;
    let draftField = field;
    if (source === "geo_context") {
        const geoField = GEO_CONTEXT_FIELDS[field];
        if (!geoField) return null;
        draftField = `geo_context_snapshot.${geoField}`;
    }
    const draftValue = source === "geo_context" ? normaliseGeoInputValue(field, value) : value;
    return {
        draft_id: JSON.stringify([documentId, aggregateType, aggregateId, draftField]),
        document_id: documentId,
        aggregate_type: aggregateType,
        aggregate_id: aggregateId,
        field: draftField,
        value: draftValue,
        updated_at: new Date().toISOString()
    };
}

function inputDraftVersion(draft) {
    return Number.isInteger(draft?.version) ? draft.version : 0;
}

function isSameInputDraft(left, right) {
    if (!left || !right || left.draft_id !== right.draft_id) return false;
    if (left === right) return true;
    return inputDraftVersion(left) === inputDraftVersion(right)
        && left.updated_at === right.updated_at
        && Object.is(left.value, right.value);
}

function backfillDraftMetadataKey(documentId) {
    return `rlpe.annotationBackfillDrafts.${documentId}`;
}

function isCanonicalBackfillDraftSnapshot(documentId, draft) {
    if (!draft || typeof draft !== "object" || Array.isArray(draft)) return false;
    if (draft.document_id !== documentId || typeof draft.draft_id !== "string") return false;
    if (typeof draft.updated_at !== "string" || draft.updated_at.trim() === "") return false;
    if (!Object.hasOwn(draft, "value")
        || [draft.aggregate_type, draft.aggregate_id, draft.field].some((value) => typeof value !== "string" || value.trim() === "")) {
        return false;
    }
    try {
        const parts = JSON.parse(draft.draft_id);
        return Array.isArray(parts) && parts.length === 4
            && parts[0] === documentId
            && parts[1] === draft.aggregate_type
            && parts[2] === draft.aggregate_id
            && parts[3] === draft.field;
    } catch {
        return false;
    }
}

function readBackfillDraftMetadata(documentId) {
    try {
        const raw = localStorage.getItem(backfillDraftMetadataKey(documentId));
        if (raw === null) return {};
        const value = JSON.parse(raw);
        if (!value || typeof value !== "object" || Array.isArray(value)) {
            throw new Error("Invalid backfill draft metadata");
        }
        for (const entry of Object.values(value)) {
            if (!entry || typeof entry !== "object" || Array.isArray(entry)
                || entry.document_id !== documentId
                || !Array.isArray(entry.drafts)) {
                throw new Error("Invalid backfill draft metadata entry");
            }
            for (const draft of entry.drafts) {
                if (!isCanonicalBackfillDraftSnapshot(documentId, draft)) {
                    throw new Error("Invalid backfill draft snapshot");
                }
            }
        }
        return value;
    } catch (error) {
        console.error("Backfill draft metadata read failed", error);
        return null;
    }
}

function writeBackfillDraftMetadata(documentId, metadata) {
    try {
        if (Object.keys(metadata).length === 0) localStorage.removeItem(backfillDraftMetadataKey(documentId));
        else localStorage.setItem(backfillDraftMetadataKey(documentId), JSON.stringify(metadata));
        return true;
    } catch (error) {
        console.error("Backfill draft metadata write failed", error);
        return false;
    }
}

function persistBackfillDraftSnapshots(documentId, eventId, drafts) {
    const metadata = readBackfillDraftMetadata(documentId);
    if (!metadata) return false;
    metadata[eventId] = {
        document_id: documentId,
        drafts: (Array.isArray(drafts) ? drafts : []).map((draft) => ({ ...draft }))
    };
    return writeBackfillDraftMetadata(documentId, metadata);
}

function readBackfillDraftSnapshots(documentId, eventId) {
    const metadata = readBackfillDraftMetadata(documentId);
    if (!metadata || !Object.hasOwn(metadata, eventId)) return null;
    const entry = metadata[eventId];
    return Array.isArray(entry?.drafts) ? entry.drafts : [];
}

function backfillDraftSnapshotsForDocument(documentId) {
    const metadata = readBackfillDraftMetadata(documentId);
    if (!metadata) return null;
    return Object.values(metadata)
        .flatMap((entry) => entry?.document_id === documentId && Array.isArray(entry.drafts) ? entry.drafts : []);
}

function discardBackfillDraftSnapshots(documentId, eventIds) {
    const ids = new Set(Array.isArray(eventIds) ? eventIds : []);
    if (ids.size === 0) return;
    const metadata = readBackfillDraftMetadata(documentId);
    if (!metadata) return false;
    let changed = false;
    for (const eventId of ids) {
        if (Object.hasOwn(metadata, eventId)) {
            delete metadata[eventId];
            changed = true;
        }
    }
    if (changed) return writeBackfillDraftMetadata(documentId, metadata);
    return true;
}

function discardBackfillDraftSnapshotsForDiagnostic(documentId, diagnostic) {
    const eventIds = diagnosticChain(diagnostic).flatMap((item) => rejectedEventInfos(item))
        .map((event) => event.event_id)
        .filter(Boolean);
    discardBackfillDraftSnapshots(documentId, eventIds);
}

function persistInputDraft(draft, schedule = true) {
    const version = (inputDraftVersions.get(draft.draft_id) || 0) + 1;
    inputDraftVersions.set(draft.draft_id, version);
    draft.version = version;
    inputDraftsForDocument(draft.document_id).set(draft.draft_id, draft);
    blockedInputDraftIds.delete(draft.draft_id);
    void localStore.saveInputDraft(draft).catch((error) => {
        console.error("Input draft save failed", error);
        if (currentDocument?.documentId === draft.document_id) {
            setSaveStatus("自动保存：输入草稿保存失败，请保持页面打开", "error");
            showToast(`输入草稿保存失败：${error.message}`, "error");
        }
    });
    if (schedule) scheduleInputDraftSync(draft);
}

function handleInputDraft(cardId, field, value, card, source) {
    const draft = createInputDraft(cardId, field, value, card, source);
    if (!draft) return;
    persistInputDraft(draft);
    if (source === "specimen_card" && (field === "genus" || field === "species")) {
        renderDocumentTree();
        renderEvidencePanel();
    }
}

async function discardInputDraftsForFields(documentId, cardId, fields) {
    const drafts = inputDraftsForDocument(documentId);
    const targets = [...drafts.values()].filter((draft) => draft.aggregate_type === "specimen_card"
        && draft.aggregate_id === cardId
        && fields.includes(draft.field));
    let firstError = null;
    for (const draft of targets) {
        try {
            if (!await clearInputDraftIfUnchanged(draft, { strict: true })) {
                firstError ||= new Error("输入草稿已变更或版本冲突，未清理。");
            }
        } catch (error) {
            firstError ||= error;
        }
    }
    if (firstError) throw firstError;
}

function handleSpecimenInputChange(cardId, changes, card) {
    const drafts = [];
    for (const [field, value] of Object.entries(changes || {})) {
        const draft = createInputDraft(cardId, field, value, card, "specimen_card");
        if (!draft) continue;
        persistInputDraft(draft, false);
        cancelInputDraftTimer(draft.draft_id);
        drafts.push(draft);
    }
    for (const draft of drafts) enqueueInputDraftSync(draft);
}

function handleGeoContextInputChange(cardId, changes, card) {
    const drafts = [];
    for (const [field, value] of Object.entries(changes || {})) {
        const draft = createInputDraft(cardId, field, value, card, "geo_context");
        if (!draft) continue;
        persistInputDraft(draft, false);
        cancelInputDraftTimer(draft.draft_id);
        drafts.push(draft);
    }
    for (const draft of drafts) enqueueInputDraftSync(draft);
}

function cancelInputDraftTimer(draftId) {
    const timer = inputDraftTimers.get(draftId);
    if (timer !== undefined) {
        clearTimeout(timer);
        inputDraftTimers.delete(draftId);
    }
}

function scheduleInputDraftSync(draft, delay = INPUT_DRAFT_DEBOUNCE_MS) {
    if (draft.blocked === true || blockedInputDraftIds.has(draft.draft_id)) return;
    cancelInputDraftTimer(draft.draft_id);
    const timer = setTimeout(() => {
        inputDraftTimers.delete(draft.draft_id);
        enqueueInputDraftSync(draft);
    }, delay);
    inputDraftTimers.set(draft.draft_id, timer);
}

function enqueueInputDraftSync(draft) {
    const task = inputDraftSyncQueue.then(() => syncInputDraft(draft));
    inputDraftSyncQueue = task.catch((error) => console.error("Input draft sync failed", error));
    return task;
}

function isInputDraftSyncCurrent(draft) {
    const current = inputDraftsForDocument(draft.document_id).get(draft.draft_id);
    return isSameInputDraft(current, draft) && current.blocked !== true
        && draft.blocked !== true && !blockedInputDraftIds.has(draft.draft_id);
}

async function syncInputDraft(draft) {
    const session = captureDocumentSession();
    if (!session?.ready || session.document.documentId !== draft.document_id) return;
    if (!isInputDraftSyncCurrent(draft)) return;
    if (draftMatchesState(session.state, draft)) {
        try {
            const pending = await localStore.pending(draft.document_id);
            if (pending.length === 0) await clearInputDraftIfUnchanged(draft);
        } catch (error) {
            console.error("Input draft confirmation check failed", error);
        }
        return;
    }
    if (isAnnotationStateStale(session.document.documentId)) {
        setSaveStatus("自动保存：revision 冲突，输入草稿已保留，请刷新核对", "error");
        return;
    }

    let result;
    if (draft.aggregate_type === "geo_context") {
        const entry = Object.entries(session.state.specimen_cards)
            .find(([, card]) => card.geo_context_id === draft.aggregate_id);
        if (!entry) return;
        const inputName = Object.keys(GEO_CONTEXT_FIELDS).find((name) => GEO_CONTEXT_FIELDS[name] === draft.field);
        if (!inputName) return;
        result = await handleGeoContextUpdate(entry[0], { [inputName]: draft.value }, { guard: () => isInputDraftSyncCurrent(draft) });
    } else if (draft.field.startsWith("geo_context_snapshot.")) {
        const geoField = draft.field.slice("geo_context_snapshot.".length);
        const inputName = Object.keys(GEO_CONTEXT_FIELDS).find((name) => GEO_CONTEXT_FIELDS[name] === geoField);
        if (!inputName) return;
        result = await handleGeoContextUpdate(draft.aggregate_id, { [inputName]: draft.value }, { guard: () => isInputDraftSyncCurrent(draft) });
    } else {
        result = await handleSpecimenUpdate(draft.aggregate_id, { [draft.field]: draft.value }, { guard: () => isInputDraftSyncCurrent(draft) });
    }

    if (result?.code === "blocked") return;
    if (result?.queued === false) {
        await clearInputDraftIfUnchanged(draft);
    } else if (result?.diagnostic?.permanent === true) {
        await blockInputDraft(draft);
    } else if (result?.code === "busy") {
        scheduleInputDraftSync(draft);
    }
}

function draftMatchesState(state, draft) {
    if (!state || state.document_id !== draft.document_id) return false;
    if (draft.aggregate_type === "geo_context") {
        return state.geo_contexts[draft.aggregate_id]?.[draft.field] === draft.value;
    }
    const card = state.specimen_cards[draft.aggregate_id];
    if (!card) return false;
    if (draft.field.startsWith("geo_context_snapshot.")) {
        const field = draft.field.slice("geo_context_snapshot.".length);
        if (card.geo_context_id) return state.geo_contexts[card.geo_context_id]?.[field] === draft.value;
        return card.geo_context_snapshot?.[field] === draft.value;
    }
    return card[draft.field] === draft.value;
}

async function clearInputDraftIfUnchanged(draft, { strict = false } = {}) {
    const drafts = inputDraftsForDocument(draft.document_id);
    const current = drafts.get(draft.draft_id);
    if (!isSameInputDraft(current, draft)) return false;
    let result;
    try {
        result = await localStore.clearInputDraftIfVersion(current.draft_id, inputDraftVersion(current));
    } catch (error) {
        console.error("Confirmed input draft cleanup failed", error);
        if (strict) {
            const latest = drafts.get(draft.draft_id);
            if (isSameInputDraft(latest, current)) await blockInputDraft(latest);
            throw new Error(`清理输入草稿失败：${error?.message || String(error)}`, { cause: error });
        }
        return false;
    }
    if (result?.status === "stale") {
        markInputDraftBlocked(current);
        preserveBlockedDraftAfterStale(current, result);
        if (currentDocument?.documentId === draft.document_id) {
            renderSelectedSpecimen();
            setSaveStatus("自动保存：检测到较新输入草稿，清理结果未确认，请保持页面打开并刷新核对", "error");
            showToast("检测到较新输入草稿，旧草稿未清理；请保持页面打开并刷新核对。", "error");
        }
        return false;
    }
    if (result?.status === "older") {
        await blockInputDraft(current);
        if (currentDocument?.documentId === draft.document_id) {
            setSaveStatus("自动保存：数据库草稿版本较旧，清理未确认，当前草稿已阻止同步", "error");
            showToast("数据库草稿版本较旧，当前草稿已阻止同步；请保持页面打开并刷新核对。", "error");
        }
        return false;
    }
    if (result?.status !== "deleted" && result?.status !== "missing") return false;
    const latest = drafts.get(draft.draft_id);
    if (!isSameInputDraft(latest, current)) {
        if (latest && currentDocument?.documentId === draft.document_id) {
            setSaveStatus("自动保存：清理期间检测到较新输入草稿，未恢复旧版本，请保持页面打开并刷新核对", "error");
            showToast("清理期间检测到较新输入草稿，未恢复旧版本；请保持页面打开并刷新核对。", "error");
        }
        return false;
    }
    drafts.delete(draft.draft_id);
    blockedInputDraftIds.delete(draft.draft_id);
    cancelInputDraftTimer(draft.draft_id);
    if (currentDocument?.documentId === draft.document_id) {
        renderSelectedSpecimen();
        renderValidation();
        if (inputDraftsForDocument(draft.document_id).size === 0) {
            scheduleAnnotationStateReconcile();
        }
    }
    return true;
}

function captureInputDraftsForFields(documentId, cardId, fields) {
    return [...inputDraftsForDocument(documentId).values()]
        .filter((draft) => draft.aggregate_type === "specimen_card"
            && draft.aggregate_id === cardId
            && fields.includes(draft.field))
        .map((draft) => ({ ...draft }));
}

async function clearInputDraftSnapshots(drafts) {
    const snapshots = Array.isArray(drafts) ? drafts : [];
    let allCleared = true;
    let firstError = null;
    for (const draft of snapshots) {
        try {
            if (!await clearInputDraftIfUnchanged(draft, { strict: true })) allCleared = false;
        } catch (error) {
            allCleared = false;
            if (!firstError) firstError = error;
        }
    }
    if (!allCleared) {
        const blocked = await blockInputDrafts(snapshots);
        if (!blocked) {
            throw new Error("回填草稿清理失败，且旧草稿阻止状态保存失败。", { cause: firstError });
        }
    }
    if (firstError) throw firstError;
    return allCleared;
}

function hasUnclearedBackfillSnapshot(drafts) {
    return (Array.isArray(drafts) ? drafts : []).some((draft) => {
        if (blockedInputDraftIds.has(draft.draft_id)) return true;
        const current = inputDraftsForDocument(draft.document_id).get(draft.draft_id);
        return Boolean(current && isSameInputDraft(current, draft));
    });
}

async function clearInputDraftsForEvent(documentId, event) {
    const payload = event.payload || {};
    for (const draft of [...inputDraftsForDocument(documentId).values()]) {
        if (draft.aggregate_type !== event.aggregate_type || draft.aggregate_id !== event.aggregate_id) continue;
        let value;
        if (Object.hasOwn(payload, draft.field)) {
            value = payload[draft.field];
        } else if (draft.field.startsWith("geo_context_snapshot.")) {
            value = payload.geo_context_snapshot?.[draft.field.slice("geo_context_snapshot.".length)];
        } else {
            continue;
        }
        if (Object.is(value, draft.value)) await clearInputDraftIfUnchanged(draft, { strict: true });
    }
}

async function clearInputDraftsForSyncedEvents(documentId, synced) {
    for (const item of Array.isArray(synced) ? synced : []) {
        if (item.document_id !== documentId) continue;
        const persistedSnapshots = readBackfillDraftSnapshots(documentId, item.event_id);
        if (persistedSnapshots) {
            const cleared = await clearInputDraftSnapshots(persistedSnapshots);
            if (!cleared && hasUnclearedBackfillSnapshot(persistedSnapshots)) {
                const blocked = await blockInputDrafts(persistedSnapshots);
                if (!blocked) throw new Error("回填草稿清理失败，且旧草稿阻止状态保存失败。");
                continue;
            }
            discardBackfillDraftSnapshots(documentId, [item.event_id]);
            continue;
        }
        const record = annotationEventRecords.get(item.event_id);
        if (!record) continue;
        if (Object.hasOwn(record, "inputDraftsToClearAfterSync")) {
            await clearInputDraftSnapshots(record.inputDraftsToClearAfterSync);
        } else {
            await clearInputDraftsForEvent(documentId, record.event);
        }
    }
}

function markInputDraftBlocked(draft) {
    const drafts = inputDraftsForDocument(draft.document_id);
    const current = drafts.get(draft.draft_id);
    if (!isSameInputDraft(current, draft)) return null;
    if (current.blocked === true) {
        blockedInputDraftIds.add(draft.draft_id);
        return current;
    }
    blockedInputDraftIds.add(draft.draft_id);
    cancelInputDraftTimer(draft.draft_id);
    if (currentDocument?.documentId === draft.document_id && draft.aggregate_type === "specimen_card") {
        specimenCard.clearInputDrafts(draft.aggregate_id, [draft.field]);
    }
    return current;
}

function preserveBlockedDraftAfterStale(current, result) {
    const drafts = inputDraftsForDocument(current.document_id);
    const active = drafts.get(current.draft_id) || current;
    const latest = result?.draft;
    const latestVersion = Number.isInteger(latest?.version)
        ? latest.version
        : (Number.isInteger(result?.version) ? result.version : inputDraftVersion(active));
    if (latestVersion > inputDraftVersion(active)) {
        active.version = latestVersion;
        if (latest && Object.hasOwn(latest, "value")) active.value = latest.value;
        if (typeof latest?.updated_at === "string") active.updated_at = latest.updated_at;
    }
    inputDraftVersions.set(
        current.draft_id,
        Math.max(inputDraftVersions.get(current.draft_id) || 0, latestVersion, inputDraftVersion(active))
    );
    active.blocked = true;
    blockedInputDraftIds.add(current.draft_id);
    cancelInputDraftTimer(current.draft_id);
    return active;
}

async function persistBlockedInputDraft(current) {
    const drafts = inputDraftsForDocument(current.document_id);
    const expectedVersion = inputDraftVersion(current);
    try {
        const result = await localStore.saveInputDraftIfVersion(current, expectedVersion);
        if (result?.status === "stale") {
            preserveBlockedDraftAfterStale(current, result);
            if (currentDocument?.documentId === current.document_id) {
                renderSelectedSpecimen();
                setSaveStatus("自动保存：检测到较新输入草稿，阻止状态尚未确认", "error");
                showToast("检测到较新输入草稿，当前草稿已阻止同步；请保持页面打开并刷新核对。", "error");
            }
            return false;
        }
        if (result?.status === "missing") {
            if (isSameInputDraft(drafts.get(current.draft_id), current)) {
                current.blocked = true;
                if (currentDocument?.documentId === current.document_id) {
                    renderSelectedSpecimen();
                    setSaveStatus("自动保存：输入草稿阻止状态保存失败，请保持页面打开", "error");
                    showToast("输入草稿阻止状态保存失败，当前草稿仍保留在内存中；请保持页面打开。", "error");
                }
                return false;
            }
            return true;
        }
    } catch (error) {
        console.error("Blocked input draft save failed", error);
        try {
            const result = await localStore.clearInputDraftIfVersion(current.draft_id, expectedVersion);
            if (result?.status === "stale") {
                preserveBlockedDraftAfterStale(current, result);
                if (currentDocument?.documentId === current.document_id) {
                    renderSelectedSpecimen();
                    setSaveStatus("自动保存：检测到较新输入草稿，阻止状态尚未确认", "error");
                    showToast("检测到较新输入草稿，当前草稿已阻止同步；请保持页面打开并刷新核对。", "error");
                }
                return false;
            }
            if (result?.status === "missing" || result.version < expectedVersion) {
                if (isSameInputDraft(drafts.get(current.draft_id), current)) current.blocked = true;
                if (currentDocument?.documentId === current.document_id) {
                    renderSelectedSpecimen();
                    setSaveStatus("自动保存：新输入草稿阻止状态保存失败，请保持页面打开", "error");
                    const olderDraftMessage = result?.status === "older"
                        ? "较旧数据库草稿仍保留，但新版本阻止状态保存失败；当前新草稿仍保留在内存中，请保持页面打开。"
                        : "旧版本已清理，但新版本阻止状态保存失败；当前新草稿仍保留在内存中，请保持页面打开。";
                    showToast(olderDraftMessage, "error");
                }
                return false;
            }
        } catch (clearError) {
            console.error("Blocked input draft isolation failed", clearError);
            if (currentDocument?.documentId === current.document_id) {
                renderSelectedSpecimen();
                setSaveStatus("自动保存：输入草稿阻止状态保存失败，请保持页面打开", "error");
                showToast("输入草稿阻止状态保存失败，且无法删除旧草稿；请保持页面打开。", "error");
            }
            return false;
        }
        if (isSameInputDraft(drafts.get(current.draft_id), current)) {
            drafts.delete(current.draft_id);
        }
        if (currentDocument?.documentId === current.document_id) {
            renderSelectedSpecimen();
            setSaveStatus("自动保存：输入草稿阻止状态保存失败，旧草稿已删除", "error");
            showToast("输入草稿阻止状态保存失败，旧草稿已删除以避免刷新后复活。", "error");
        }
        return true;
    }
    if (isSameInputDraft(drafts.get(current.draft_id), current)) {
        drafts.delete(current.draft_id);
    }
    if (currentDocument?.documentId === current.document_id) renderSelectedSpecimen();
    return true;
}

async function blockInputDraft(draft) {
    const current = markInputDraftBlocked(draft);
    if (!current) return true;
    return persistBlockedInputDraft(current);
}

async function blockInputDrafts(drafts) {
    const pending = [];
    for (const draft of Array.isArray(drafts) ? drafts : []) {
        const current = markInputDraftBlocked(draft);
        if (current) pending.push(current);
    }
    let ok = true;
    for (const current of pending) {
        if (!await persistBlockedInputDraft(current)) ok = false;
    }
    return ok;
}

async function blockInputDraftsForDiagnostic(documentId, diagnostic) {
    const rejections = rejectedEventInfos(diagnostic);
    if (rejections.length === 0 && diagnostic?.aggregate_type && diagnostic?.aggregate_id) {
        rejections.push(diagnostic);
    }
    const matched = [];
    for (const draft of [...inputDraftsForDocument(documentId).values()]) {
        for (const rejection of rejections) {
            if (draft.aggregate_type !== rejection.aggregate_type || draft.aggregate_id !== rejection.aggregate_id) continue;
            const fields = new Set(Array.isArray(rejection.fields) ? rejection.fields : []);
            if (fields.size > 0 && !fields.has(draft.field)
                && !(draft.field.startsWith("geo_context_snapshot.") && fields.has("geo_context_snapshot"))) continue;
            if (rejection.values && Object.hasOwn(rejection.values, draft.field)
                && !Object.is(rejection.values[draft.field], draft.value)) continue;
            matched.push(draft);
            break;
        }
    }
    return !await blockInputDrafts(matched);
}

async function pruneConfirmedInputDrafts(documentId, state) {
    for (const draft of [...inputDraftsForDocument(documentId).values()]) {
        if (draftMatchesState(state, draft)) await clearInputDraftIfUnchanged(draft);
    }
}

async function loadInputDraftMap(documentId) {
    try {
        const drafts = await localStore.loadInputDrafts(documentId);
        const snapshots = backfillDraftSnapshotsForDocument(documentId);
        if (snapshots === null) {
            const map = new Map();
            for (const draft of Array.isArray(drafts) ? drafts : []) {
                if (draft && typeof draft.draft_id === "string") map.set(draft.draft_id, draft);
            }
            inputDraftsByDocument.set(documentId, map);
            const blocked = await blockInputDrafts([...map.values()]);
            if (blocked) inputDraftsByDocument.set(documentId, new Map());
            if (currentDocument?.documentId === documentId) {
                setSaveStatus(blocked
                    ? "自动保存：回填草稿关联损坏，未同步输入已阻止同步"
                    : "自动保存：回填草稿关联损坏，且阻止状态保存失败", "error");
                showToast(blocked
                    ? "回填草稿关联损坏，未同步输入已阻止同步；请检查浏览器存储后刷新核对。"
                    : "回填草稿关联损坏，且阻止状态保存失败；请保持页面打开。", "error");
            }
            return blocked;
        }
        const snapshotsByDraftId = new Map();
        for (const snapshot of snapshots) {
            if (typeof snapshot?.draft_id !== "string" || !Number.isInteger(snapshot.version)) continue;
            const current = snapshotsByDraftId.get(snapshot.draft_id);
            if (!current || snapshot.version > current.version) snapshotsByDraftId.set(snapshot.draft_id, snapshot);
        }
        const map = new Map();
        for (const draft of Array.isArray(drafts) ? drafts : []) {
            if (!draft || typeof draft.draft_id !== "string") continue;
            if (draft.blocked === true) {
                blockedInputDraftIds.add(draft.draft_id);
                continue;
            }
            let version = Number.isInteger(draft.version) ? draft.version : 0;
            const snapshot = snapshotsByDraftId.get(draft.draft_id);
            if (snapshot && snapshot.version > version) {
                const upgraded = {
                    ...draft,
                    value: snapshot.value,
                    updated_at: snapshot.updated_at,
                    version: snapshot.version
                };
                try {
                    const result = await localStore.upgradeInputDraftIfVersion(upgraded, snapshot.version);
                    if (result?.status === "saved") {
                        draft.value = upgraded.value;
                        draft.updated_at = upgraded.updated_at;
                        version = upgraded.version;
                    } else if (result?.status === "stale" && result.draft) {
                        if (result.draft.blocked === true) {
                            blockedInputDraftIds.add(draft.draft_id);
                            continue;
                        }
                        draft.value = result.draft.value;
                        draft.updated_at = result.draft.updated_at;
                        version = Number.isInteger(result.draft.version) ? result.draft.version : 0;
                    } else if (result?.status === "missing") {
                        continue;
                    }
                } catch (error) {
                    console.error("Input draft snapshot version write-back failed", error);
                    draft.value = upgraded.value;
                    draft.updated_at = upgraded.updated_at;
                    version = upgraded.version;
                    showToast("较新输入草稿版本无法写回，已保留在内存中并提升版本下界；请保持页面打开。", "error");
                }
            }
            if (version > 0) {
                draft.version = version;
                inputDraftVersions.set(draft.draft_id, version);
            }
            blockedInputDraftIds.delete(draft.draft_id);
            map.set(draft.draft_id, draft);
        }
        inputDraftsByDocument.set(documentId, map);
        return true;
    } catch (error) {
        console.error("Input draft restore failed", error);
        showToast(`输入草稿读取失败，未同步输入仍保留在本地：${error.message}`, "error");
        return false;
    }
}

async function scheduleRestoredInputDrafts(documentId) {
    if (currentDocument?.documentId !== documentId || !annotationStateReady) return;
    let pending = [];
    try {
        pending = await localStore.pending(documentId);
    } catch (error) {
        console.error("Input draft queue check failed", error);
        return;
    }
    const pendingIds = new Set(pending.map((event) => event.event_id));
    const metadata = readBackfillDraftMetadata(documentId);
    if (!metadata) {
        if (currentDocument?.documentId === documentId) {
            setSaveStatus("自动保存：回填草稿关联损坏，未同步输入已阻止同步", "error");
        }
        return;
    }
    for (const eventId of Object.keys(metadata)) {
        if (pendingIds.has(eventId)) continue;
        const snapshots = readBackfillDraftSnapshots(documentId, eventId);
        try {
            const cleared = await clearInputDraftSnapshots(snapshots);
            if (!cleared && hasUnclearedBackfillSnapshot(snapshots)) {
                const blocked = await blockInputDrafts(snapshots);
                if (!blocked) throw new Error("回填草稿清理失败，且旧草稿阻止状态保存失败。");
                continue;
            }
            discardBackfillDraftSnapshots(documentId, [eventId]);
        } catch (error) {
            console.error("Confirmed backfill draft cleanup failed", error);
            if (currentDocument?.documentId === documentId) {
                setSaveStatus("自动保存：回填草稿清理失败，请保持页面打开", "error");
            }
        }
    }
    if (pending.length > 0) return;
    const snapshots = backfillDraftSnapshotsForDocument(documentId);
    if (!snapshots) return;
    const protectedDraftIds = new Set(snapshots.map((draft) => draft.draft_id));
    for (const draft of inputDraftsForDocument(documentId).values()) {
        if (protectedDraftIds.has(draft.draft_id)) continue;
        scheduleInputDraftSync(draft);
    }
}

function withInputDrafts(card) {
    const documentId = currentDocument?.documentId;
    if (!documentId) return card;
    let next = { ...card };
    let context = card.geo_context_id
        ? annotationState.geo_contexts[card.geo_context_id]
        : card.geo_context_snapshot || card.geo_context || null;
    let snapshot = card.geo_context_snapshot ? { ...card.geo_context_snapshot } : null;
    context = context ? { ...context } : null;
    for (const draft of inputDraftsForDocument(documentId).values()) {
        if (blockedInputDraftIds.has(draft.draft_id)) continue;
        if (draft.aggregate_type === "specimen_card" && draft.aggregate_id === card.id) {
            if (draft.field.startsWith("geo_context_snapshot.")) {
                const field = draft.field.slice("geo_context_snapshot.".length);
                snapshot = { ...(snapshot || {}), [field]: draft.value };
                if (!card.geo_context_id) {
                    next.geo_context_snapshot = snapshot;
                    context = snapshot;
                } else {
                    context = { ...(context || {}), [field]: draft.value };
                }
            } else {
                next[draft.field] = draft.value;
            }
        } else if (draft.aggregate_type === "geo_context" && draft.aggregate_id === card.geo_context_id) {
            context = { ...(context || {}), [draft.field]: draft.value };
        }
    }
    if (card.geo_context_id) next.geo_context = context;
    return next;
}

function validationIssueRelatedToSelectedSpecimen(issue) {
    if (!selectedSpecimenId || !issue) return false;
    const card = annotationState.specimen_cards[selectedSpecimenId];
    if (!card) return false;
    const relatedIds = new Set([selectedSpecimenId, card.region_id, card.geo_context_id]);
    for (const evidence of relatedEvidence()) {
        relatedIds.add(evidence.id);
        relatedIds.add(evidence.region_id);
        relatedIds.add(evidence.text_anchor_id);
    }
    return relatedIds.has(issue.aggregate_id);
}

function validateAnnotationState() {
    const issues = [];
    for (const [cardId, card] of Object.entries(annotationState.specimen_cards)) {
        issues.push(...validateSpecimenCard(card, annotationState, cardId));
    }
    for (const [geoContextId, context] of Object.entries(annotationState.geo_contexts)) {
        issues.push(...validateGeoContextValues(context, geoContextId));
    }
    for (const [evidenceId, evidence] of Object.entries(annotationState.evidence)) {
        issues.push(...validateEvidencePayload(evidence, annotationState, evidenceId));
    }
    validationIssues = issues;
    renderValidation();
}

function renderValidation() {
    if (typeof specimenCard?.setValidationIssues === "function") {
        const selectedIssues = selectedSpecimenId
            ? validationIssues.filter((issue) => validationIssueRelatedToSelectedSpecimen(issue))
            : validationIssues;
        specimenCard.setValidationIssues(selectedIssues);
    }
    renderSaveStatus();
}

function setGeoContextBusy(busy) {
    geoContextBusy = Boolean(busy);
    if (typeof specimenCard?.setGeoContextBusy === "function") {
        specimenCard.setGeoContextBusy(geoContextBusy);
    }
}

function mappedGeoContextChanges(changes) {
    const payload = {};
    for (const [inputName, fieldName] of Object.entries(GEO_CONTEXT_FIELDS)) {
        if (Object.hasOwn(changes, inputName)) {
            payload[fieldName] = normaliseGeoInputValue(inputName, changes[inputName]);
        }
    }
    return payload;
}

async function handleGeoContextUpdate(cardId, changes, { guard } = {}) {
    const session = captureDocumentSession();
    if (!session?.ready) return { ok: false, code: "not_ready" };
    if (geoContextBusy) return { ok: false, code: "busy" };
    const state = session.state;
    const liveCard = state.specimen_cards[cardId];
    if (!liveCard) return { ok: false, code: "missing_card" };
    const payload = mappedGeoContextChanges(changes);
    if (Object.keys(payload).length === 0) return { ok: false, code: "empty_changes" };

    if (liveCard.geo_context_id) {
        specimenCard.prepareGeoContextEdit(cardId);
        const confirmed = await confirmAction({
            title: "编辑旧共享地质数据",
            message: "该标本仍引用旧共享地质数据。继续编辑将复制为独立快照并断开旧链接，是否继续？",
            confirmLabel: "继续编辑",
            cancelLabel: "取消"
        });
        if (!confirmed) {
            return { ok: false, queued: false, code: "legacy_link_cancelled" };
        }
    }

    const existing = resolveGeoContextValues(state, liveCard) || {};
    const snapshot = { ...existing, ...payload };
    if (typeof snapshot.id !== "string" || !snapshot.id.trim()) {
        snapshot.id = createId("ctx");
    }

    let queued = false;
    let blockingDiagnostic = null;
    let blocked = false;
    setGeoContextBusy(true);
    setSaveStatus("自动保存：正在保存地质数据…", "saving");
    try {
        await runExclusive(async () => {
            if (typeof guard === "function" && !guard()) {
                blocked = true;
                return;
            }
            const latest = state.specimen_cards[cardId];
            if (!latest) {
                throw new Error("当前标本卡已失效，请刷新后重试。");
            }
            const result = await sendAnnotationEvent(session, {
                aggregateType: "specimen_card",
                aggregateId: cardId,
                operation: "update",
                payload: { geo_context_id: null, geo_context_snapshot: snapshot }
            });
            queued = queued || result?.queued === true;
            if (hasBlockingSyncDiagnostic(session.document.documentId, result?.diagnostic)) {
                blockingDiagnostic = result?.diagnostic || localStore.diagnostics();
            }
            state.specimen_cards[cardId] = {
                ...latest,
                geo_context_id: null,
                geo_context_snapshot: snapshot
            };
        });
        if (blocked) return { ok: false, code: "blocked" };
        if (isCurrentDocumentSession(session)) {
            renderAnnotationState();
            if (blockingDiagnostic || hasBlockingSyncDiagnostic(session.document.documentId)) {
                setSaveStatus("自动保存：地质修改已保留；同批同步仍需核对", "error");
            } else if (queued || !canClaimAnnotationSaved(session.document.documentId)) {
                setSaveStatus("自动保存：修改已保存在本地待同步", "offline");
            } else {
                setSaveStatus(`自动保存：已保存（revision ${state.revision}）`, "saved");
            }
        }
        return { ok: true, queued, diagnostic: blockingDiagnostic || undefined };
    } catch (error) {
        console.error("GeoContext update failed", error);
        updateSessionRevisionFromError(session, error);
        if (isCurrentDocumentSession(session)) {
            renderAnnotationState();
            setSaveStatus("自动保存：地质数据保存失败", "error");
            showToast(`地质数据保存失败：${error.message}`, "error");
        }
        return { ok: false, queued: true, diagnostic: error?.diagnostic };
    } finally {
        setGeoContextBusy(false);
    }
}

function evidenceSummary(evidence) {
    const parts = [];
    const pageNo = evidencePageNo(evidence);
    if (pageNo) {
        parts.push(`第 ${pageNo} 页`);
    }
    if (evidence.data_type) {
        parts.push(String(evidence.data_type));
    }
    const text = evidenceTextSummary(evidence);
    if (text) {
        parts.push(text);
    }
    if (evidence.unit) {
        parts.push(String(evidence.unit));
    }
    return parts.join(" · ") || evidence.id;
}

function renderEvidencePanel() {
    const card = selectedSpecimenId ? annotationState.specimen_cards[selectedSpecimenId] : null;
    if (!card) {
        const copy = evidenceCopy[currentEvidenceView] || evidenceCopy.entities;
        const empty = document.createElement("div");
        empty.className = "evidence-empty";
        const icon = document.createElement("span");
        icon.className = "empty-icon";
        icon.setAttribute("aria-hidden", "true");
        icon.textContent = copy.icon;
        const text = document.createElement("div");
        const title = document.createElement("strong");
        title.textContent = copy.title;
        const body = document.createElement("p");
        body.textContent = copy.body;
        text.append(title, body);
        empty.append(icon, text);
        elements.evidenceContent.replaceChildren(empty);
        return;
    }

    const evidence = relatedEvidence();
    const rows = [];
    if (currentEvidenceView === "entities") {
        rows.push({ label: specimenLabel(selectedSpecimenId) });
        const taxon = specimenTaxonParts(card)
            .filter((value) => typeof value === "string" && value.trim())
            .join(" ");
        if (taxon) {
            rows.push({ label: `分类 · ${taxon}` });
        }
        if (card.geo_context_id || card.geo_context_snapshot || card.geo_context) {
            rows.push({ label: "地质数据" });
        }
        for (const item of evidence) {
            rows.push({ label: `证据 · ${evidenceSummary(item)}`, evidence: item });
        }
    } else if (currentEvidenceView === "relations") {
        if (card.region_id) {
            rows.push({ label: `标本卡 → 区域 · ${card.region_id}` });
        }
        if (card.geo_context_id || card.geo_context_snapshot || card.geo_context) {
            rows.push({ label: "标本卡 → 地质数据" });
        }
        for (const item of evidence) {
            rows.push({ label: `标本卡 → 证据 · ${item.id}`, evidence: item });
        }
    } else {
        for (const item of evidence) {
            rows.push({ label: evidenceSummary(item), evidence: item });
        }
    }

    if (rows.length === 0) {
        const copy = evidenceCopy[currentEvidenceView] || evidenceCopy.evidence;
        const empty = document.createElement("div");
        empty.className = "evidence-empty";
        const icon = document.createElement("span");
        icon.className = "empty-icon";
        icon.setAttribute("aria-hidden", "true");
        icon.textContent = copy.icon;
        const text = document.createElement("div");
        const title = document.createElement("strong");
        title.textContent = copy.title;
        const body = document.createElement("p");
        body.textContent = copy.body;
        text.append(title, body);
        empty.append(icon, text);
        elements.evidenceContent.replaceChildren(empty);
        return;
    }

    const list = document.createElement("div");
    list.className = "placeholder-list";
    for (const row of rows) {
        if (row.evidence) {
            const item = document.createElement("div");
            item.className = "evidence-row";
            item.dataset.evidenceId = row.evidence.id;

            const link = document.createElement("button");
            link.type = "button";
            link.className = "evidence-link";
            link.textContent = row.label;
            link.title = row.label;
            link.addEventListener("click", () => void relocateEvidence(row.evidence));

            const remove = document.createElement("button");
            remove.type = "button";
            remove.className = "evidence-delete";
            remove.textContent = "删除";
            remove.title = "删除证据";
            remove.setAttribute("aria-label", `删除证据：${evidenceSummary(row.evidence)}`);
            remove.addEventListener("click", () => void handleEvidenceDelete(row.evidence));

            item.append(link, remove);
            list.append(item);
        } else {
            const item = document.createElement("span");
            item.textContent = row.label;
            item.title = row.label;
            list.append(item);
        }
    }
    elements.evidenceContent.replaceChildren(list);
}

async function relocateEvidence(evidence) {
    const pageNo = evidencePageNo(evidence);
    if (!pageNo) {
        showToast("该证据没有可定位的页面信息。", "error");
        return;
    }
    if (currentPage !== pageNo) {
        const rendered = await renderPage(pageNo);
        if (!rendered) {
            return;
        }
    }
    const region = annotationState.regions[evidence.region_id] || null;
    const anchor = annotationState.text_anchors[evidence.text_anchor_id] || null;
    const highlighted = annotationCanvas.highlightEvidence({ region, anchor });
    elements.pdfPage.scrollIntoView({ block: "nearest", inline: "nearest" });
    setViewerStatus(highlighted
        ? `已定位证据 · 第 ${pageNo} 页`
        : `已跳转到第 ${pageNo} 页，但证据缺少有效 bbox`);
}

function orphanedEvidenceDependencies(state, evidence) {
    const dependencies = [];
    const regionId = evidence.region_id;
    if (regionId) {
        const usedBySpecimen = Object.values(state.specimen_cards).some((card) => card.region_id === regionId);
        const usedByEvidence = Object.values(state.evidence).some((item) => (
            item.id !== evidence.id && item.region_id === regionId
        ));
        if (!usedBySpecimen && !usedByEvidence) {
            dependencies.push({ aggregateType: "region", aggregateId: regionId });
        }
    }
    const anchorId = evidence.text_anchor_id;
    if (anchorId) {
        const usedByEvidence = Object.values(state.evidence).some((item) => (
            item.id !== evidence.id && item.text_anchor_id === anchorId
        ));
        if (!usedByEvidence) {
            dependencies.push({ aggregateType: "text_anchor", aggregateId: anchorId });
        }
    }
    return dependencies;
}

async function handleEvidenceDelete(evidence) {
    const session = captureDocumentSession();
    if (!session?.ready) {
        showToast("标注状态尚未加载，无法删除证据。", "error");
        return;
    }
    const target = session.state.evidence[evidence.id];
    if (!target) {
        renderAnnotationState();
        return;
    }
    if (!window.confirm(`确定删除证据“${evidenceSummary(target)}”吗？`)) {
        return;
    }

    try {
        const results = await runExclusive(async () => {
            const sent = [await sendAnnotationEvent(session, {
                aggregateType: "evidence",
                aggregateId: target.id,
                operation: "delete",
                payload: {}
            })];
            for (const dependency of orphanedEvidenceDependencies(session.state, target)) {
                sent.push(await sendAnnotationEvent(session, {
                    ...dependency,
                    operation: "delete",
                    payload: {}
                }));
            }
            return sent;
        });
        if (isCurrentDocumentSession(session)) {
            renderAnnotationState();
            const queued = results.some((item) => item?.queued);
            showToast(queued ? "证据已删除，等待同步。" : "证据已删除。", queued ? "offline" : "success");
        }
    } catch (error) {
        updateSessionRevisionFromError(session, error);
        console.error("Evidence delete failed", error);
        if (isCurrentDocumentSession(session)) {
            renderAnnotationState();
            setSaveStatus("自动保存：证据删除失败", "error");
            showToast(`证据删除失败：${error.message}`, "error");
        }
    }
}

async function deleteCurrentFigureData() {
    const session = captureDocumentSession();
    if (!session?.ready) {
        showToast("标注状态尚未加载，无法删除图版。", "error");
        return;
    }
    const card = selectedSpecimenId ? session.state.specimen_cards[selectedSpecimenId] : null;
    if (!card) {
        showToast("请先选择一张标本卡。", "error");
        return;
    }
    let plan;
    try {
        plan = buildFigureDeletePlan(session.state, card.figure_label);
    } catch (error) {
        showToast(error.message || "无法生成删除计划。", "error");
        return;
    }
    const summary = plan.summary;
    const confirmed = await confirmAction({
        title: "删除当前图版",
        message: "确定删除 " + summary.figure_label + " 的 " + summary.specimen_cards
            + " 张标本卡、" + summary.evidence + " 条证据、" + summary.regions
            + " 个区域、" + summary.text_anchors + " 个文本锚点及 "
            + summary.geo_contexts + " 个地质上下文吗？此操作不可撤销。",
        confirmLabel: "确认删除",
        cancelLabel: "取消"
    });
    if (!confirmed) return;
    const documentId = session.document.documentId;
    deleteFigureBusyDocumentId = documentId;
    updateDeleteFigureButton();
    try {
        const results = await runExclusive(async () => {
            const sent = [];
            for (const event of plan.events) {
                sent.push(await sendAnnotationEvent(session, event));
            }
            return sent;
        });
        if (isCurrentDocumentSession(session)) {
            selectedSpecimenId = null;
            renderAnnotationState();
            const queued = results.some((item) => item?.queued);
            showToast(
                queued ? "图版已删除，等待同步。" : "图版数据已删除。",
                queued ? "offline" : "success"
            );
        }
    } catch (error) {
        updateSessionRevisionFromError(session, error);
        console.error("Figure delete failed", error);
        if (isCurrentDocumentSession(session)) {
            renderAnnotationState();
            setSaveStatus("自动保存：图版删除失败", "error");
            showToast("图版删除失败：" + error.message, "error");
        }
    } finally {
        if (deleteFigureBusyDocumentId === documentId) {
            deleteFigureBusyDocumentId = null;
        }
        updateDeleteFigureButton();
    }
}

async function ensureAnnotationExportReady(documentId) {
    const session = captureDocumentSession();
    if (!session?.ready || session.document.documentId !== documentId) {
        throw new Error("当前文档已改变，请重新打开导出面板。");
    }
    const hasInputDrafts = () => [...inputDraftsForDocument(documentId).values()]
        .some((draft) => draft.blocked !== true && !blockedInputDraftIds.has(draft.draft_id));
    if (hasInputDrafts()) {
        throw new Error("存在未同步输入草稿，请等待自动保存完成后再导出。");
    }
    if (isAnnotationStateStale(documentId) || hasBlockingSyncDiagnostic(documentId)) {
        throw new Error("当前文档仍有同步冲突，请先核对并刷新后再导出。");
    }
    const pendingBeforeFlush = await localStore.pending(documentId);
    if (pendingBeforeFlush.length > 0) {
        try {
            await localStore.flush();
        } catch (error) {
            const diagnostic = error?.diagnostic || {};
            const pendingAfterFailure = await localStore.pending(documentId);
            if (pendingAfterFailure.length > 0 || hasDocumentSyncDiagnostic(documentId, diagnostic)) {
                throw error;
            }
        }
    }
    if (!isCurrentDocumentSession(session)) {
        throw new Error("当前文档已改变，请重新打开导出面板。");
    }
    if ((await localStore.pending(documentId)).length > 0) {
        throw new Error("本地待同步事件尚未清空，请稍后重试导出。");
    }
    if (hasInputDrafts()) {
        throw new Error("存在未同步输入草稿，请等待自动保存完成后再导出。");
    }
    if (isAnnotationStateStale(documentId) || hasBlockingSyncDiagnostic(documentId)) {
        throw new Error("当前文档仍有同步冲突，请先核对并刷新后再导出。");
    }
}

function renderAnnotationState() {
    renderDocumentTree();
    annotationCanvas.setSelectedRegionId(
        selectedSpecimenId ? annotationState.specimen_cards[selectedSpecimenId]?.region_id : null
    );
    annotationCanvas.renderRegions(Object.values(annotationState.regions));
    renderSelectedSpecimen();
    renderEvidencePanel();
    validateAnnotationState();
    if (elements.exportButton) {
        elements.exportButton.disabled = !currentDocument || !annotationStateReady;
    }
    tableAnnotationPanel?.refreshState();
}

async function fetchServerAnnotationState(documentId) {
    const response = await annotationApiFetch(`/annotations/documents/${encodeURIComponent(documentId)}`, { cache: "no-store" });
    if (!response.ok) {
        const detail = await responseErrorDetail(response);
        throw new Error(`状态接口返回 HTTP ${response.status}${detail ? `：${detail.slice(0, 180)}` : ""}`);
    }
    const payload = await response.json();
    if (currentDocument?.documentId === documentId) {
        const title = typeof payload.title === "string" && payload.title.trim() ? payload.title.trim() : "";
        const filename = typeof payload.filename === "string" && payload.filename.trim() ? payload.filename.trim() : "";
        if (title) currentDocument.title = title;
        if (filename) currentDocument.filename = filename;
        saveSessionDocument(currentDocument);
        renderDocumentTree();
    }
    return normaliseState(payload, documentId);
}

function applyLoadedAnnotationState(session, state, previousState) {
    if (currentDocument !== session.document || annotationState !== previousState) {
        return false;
    }
    if (previousState?.document_id) cleanupConfirmedEventRecords(previousState.document_id);
    if (previousState !== state) {
        restoreAnnotationStateInPlace(previousState, state);
    }
    session.state = previousState;
    annotationRevisionFloors.delete(state.document_id);
    session.ready = true;
    annotationState = previousState;
    annotationStateReady = true;
    ensureSelectionForCurrentPage();
    renderAnnotationState();
    return true;
}

async function loadAnnotationState() {
    const session = captureDocumentSession();
    if (!session) {
        return false;
    }
    const isCurrentSession = () => isCurrentDocumentSession(session);
    const documentId = session.document.documentId;
    const previousState = session.state;
    staleAnnotationDocuments.delete(documentId);
    renderSaveStatus();
    await loadInputDraftMap(documentId);
    if (!isCurrentSession()) return false;
    let serverState = null;
    let serverError = null;
    try {
        serverState = await fetchServerAnnotationState(documentId);
    } catch (error) {
        serverError = error;
    }
    if (!isCurrentSession()) return false;

    if (serverState) {
        let pending = [];
        try {
            pending = await localStore.pending(documentId);
        } catch (error) {
            console.error("Local annotation queue read failed", error);
        }
        if (!isCurrentSession()) return false;
        if (pending.length > 0) {
            try {
                const synced = await localStore.flush();
                if (!isCurrentSession()) return false;
                const diagnostic = localStore.diagnostics();
                if (diagnostic?.code === "stale_revision" && (!diagnostic.document_id || diagnostic.document_id === documentId)) {
                    markAnnotationStateStale(documentId);
                    if (Number.isInteger(diagnostic.server_revision)) {
                        serverState.revision = Math.max(serverState.revision, diagnostic.server_revision);
                    }
                    pending = await localStore.pending(documentId);
                    if (!isCurrentSession()) return false;
                    try {
                        serverState = await fetchServerAnnotationState(documentId);
                    } catch {
                        // Keep the last confirmed snapshot when the authoritative refetch is unavailable.
                    }
                    if (!isCurrentSession()) return false;
                } else {
                    for (const event of pending) {
                        applyAnnotationEvent(serverState, event);
                    }
                    for (const item of Array.isArray(synced) ? synced : []) {
                        if (item.document_id === documentId && Number.isInteger(item.revision)) {
                            serverState.revision = Math.max(serverState.revision, item.revision);
                        }
                    }
                    pending = [];
                }
            } catch (error) {
                if (!isCurrentSession()) return false;
                const diagnostic = error?.diagnostic || {};
                if (diagnostic.code === "stale_revision"
                    && (!diagnostic.document_id || diagnostic.document_id === documentId)) {
                    discardBackfillDraftSnapshotsForDiagnostic(documentId, diagnostic);
                    markAnnotationStateStale(documentId);
                    if (Number.isInteger(diagnostic.server_revision)) {
                        serverState.revision = Math.max(serverState.revision, diagnostic.server_revision);
                    }
                }
                try {
                    pending = await localStore.pending(documentId);
                } catch {
                    pending = [];
                }
                if (!isCurrentSession()) return false;
                if (diagnostic.permanent === true) {
                    try {
                        serverState = await fetchServerAnnotationState(documentId);
                    } catch {
                        // Keep the last confirmed server snapshot when the refetch is unavailable.
                    }
                    if (!isCurrentSession()) return false;
                }
            }
        }

        if (!isCurrentSession()) return false;
        localStore.cacheState(serverState);
        await pruneConfirmedInputDrafts(documentId, serverState);
        if (!isCurrentSession()) return false;
        if (pending.length > 0) {
            replayAnnotationEvents(serverState, pending);
        }
        const applied = applyLoadedAnnotationState(session, serverState, previousState);
        if (!applied || !isCurrentSession()) {
            return false;
        }
        if (isAnnotationStateStale(documentId)) {
            setSaveStatus("自动保存：检测到 revision 冲突，草稿已保留，请刷新核对", "error");
            showToast("本地草稿与服务端 revision 冲突，未静默覆盖。", "error");
        } else if (pending.length > 0) {
            setSaveStatus(`自动保存：已恢复 ${pending.length} 个待同步事件`, "offline");
        } else {
            settledAnnotationDocuments.add(documentId);
            setSaveStatus(`自动保存：已加载（revision ${serverState.revision}）`, "saved");
        }
        await scheduleRestoredInputDrafts(documentId);
        return isCurrentSession();
    }

    try {
        const restored = await localStore.load(documentId);
        if (!isCurrentSession()) return false;
        if (!restored.state) {
            throw serverError || new Error("没有可用的本地标注快照。");
        }
        await pruneConfirmedInputDrafts(documentId, localStore.readCachedState(documentId) || restored.state);
        if (!isCurrentSession()) return false;
        const applied = applyLoadedAnnotationState(session, restored.state, previousState);
        if (!applied || !isCurrentSession()) {
            return false;
        }
        if (restored.pendingEvents.length > 0) {
            setSaveStatus(`自动保存：离线恢复 ${restored.pendingEvents.length} 个待同步事件`, "offline");
        } else {
            setSaveStatus(`自动保存：已从本地快照恢复（revision ${restored.state.revision}）`, "saved");
        }
        await scheduleRestoredInputDrafts(documentId);
        return isCurrentSession();
    } catch (error) {
        if (!isCurrentSession()) return false;
        console.error("Annotation state load failed", error);
        if (isCurrentSession()) {
            annotationState = createEmptyState(documentId);
            session.state = annotationState;
            session.ready = false;
            annotationStateReady = false;
            staleAnnotationDocuments.delete(documentId);
            selectedSpecimenId = null;
            renderAnnotationState();
            setSaveStatus("自动保存：状态加载失败", "error");
            showToast(`标注状态加载失败：${error.message}`, "error");
        }
        return false;
    }
}

async function reloadStaleDocument() {
    const session = captureDocumentSession();
    if (!session || !isAnnotationStateStale(session.document.documentId)) return;
    const documentId = session.document.documentId;
    const confirmed = await confirmAction({
        title: "丢弃冲突并重新加载？",
        message: `将丢弃文档“${session.document.title || session.document.filename}”的本地待同步事件，保留服务端状态和输入草稿。此操作不会自动执行。`,
        confirmLabel: "丢弃并重新加载",
        cancelLabel: "取消"
    });
    if (!confirmed || !isCurrentDocumentSession(session) || !isAnnotationStateStale(documentId)) return;

    if (elements.reloadStaleButton) elements.reloadStaleButton.disabled = true;
    try {
        await localStore.discardPendingDocumentEvents(documentId);
        writeBackfillDraftMetadata(documentId, {});
        staleAnnotationDocuments.delete(documentId);
        rejectionStatusDocuments.delete(documentId);
        settledAnnotationDocuments.delete(documentId);
        annotationRevisionFloors.delete(documentId);
        for (const [eventId, record] of annotationEventRecords) {
            if (record.event.document_id === documentId) annotationEventRecords.delete(eventId);
        }
        if (!isCurrentDocumentSession(session)) return;
        const loaded = await loadAnnotationState();
        if (isCurrentDocumentSession(session)) {
            if (loaded) {
                showToast("已丢弃本地待同步事件并重新加载服务端状态。", "success");
            } else {
                setSaveStatus("自动保存：冲突已丢弃，但状态重新加载失败", "error");
            }
        }
    } catch (error) {
        console.error("Stale annotation document reload failed", error);
        if (isCurrentDocumentSession(session)) {
            setSaveStatus("自动保存：丢弃冲突失败，请稍后重试", "error");
            showToast(`丢弃冲突失败：${error.message}`, "error");
        }
    } finally {
        if (elements.reloadStaleButton) elements.reloadStaleButton.disabled = false;
        renderSaveStatus();
    }
}

function currentPageStatusMessage() {
    if (!currentDocument) {
        return "未打开文档";
    }
    const base = `第 ${currentPage} / ${currentDocument.pageCount} 页`;
    if (currentPageHasText) {
        return base;
    }
    if (viewer?.ocrStatus === "ready") {
        return `${base} · 未检测到文本层，已加载 ${viewer.ocrSpans.length} 个 OCR 文本片段`;
    }
    if (viewer?.ocrStatus === "loading") {
        return `${base} · 未检测到文本层，正在加载 OCR…`;
    }
    return `${base} · 未检测到文本层，可使用框选后手动录入（低可信）`;
}

function ensurePageRenderFallback() {
    if (renderFallback) {
        return renderFallback;
    }
    const element = document.createElement("div");
    element.id = "pdf-render-fallback";
    element.className = "empty-state pdf-empty";
    element.dataset.state = "loading";
    element.setAttribute("aria-live", "polite");

    const title = document.createElement("strong");
    const message = document.createElement("p");
    const image = document.createElement("img");
    image.alt = "PDF 页面图片回退";
    image.hidden = true;
    Object.assign(image.style, {
        maxWidth: "100%",
        maxHeight: "65vh",
        objectFit: "contain",
        border: "1px solid var(--border)",
        background: "#fff"
    });

    const retry = document.createElement("button");
    retry.type = "button";
    retry.className = "button button-primary";
    retry.textContent = "重试渲染";
    retry.disabled = true;
    retry.addEventListener("click", () => {
        if (!renderFallback || currentDocument?.documentId !== renderFallback.documentId) {
            return;
        }
        const pageNo = renderFallback.pageNo;
        clearPageRenderFallback();
        void renderPage(pageNo);
    });

    element.append(title, message, image, retry);
    elements.pdfViewport.append(element);
    renderFallback = { element, title, message, image, retry, documentId: null, pageNo: null, sequence: null };
    return renderFallback;
}

function clearPageRenderFallback() {
    if (renderFallback) {
        renderFallback.sequence = null;
        renderFallback.element.remove();
        renderFallback = null;
    }
    elements.canvasHost.hidden = false;
    elements.overlay.hidden = false;
    syncOverlayToolState();
}

function isActivePageRenderFallback(fallback, sequence) {
    return renderFallback === fallback
        && fallback.sequence === sequence
        && sequence === renderSequence
        && currentDocument?.documentId === fallback.documentId;
}

async function showPageRenderFallback(documentId, pageNo, sequence) {
    const fallback = ensurePageRenderFallback();
    fallback.documentId = documentId;
    fallback.pageNo = pageNo;
    fallback.sequence = sequence;
    fallback.element.hidden = false;
    fallback.element.dataset.state = "loading";
    fallback.title.textContent = "页面渲染失败";
    fallback.message.textContent = "正在加载页面图片；回退视图仅用于查看，不能绘制标注。";
    fallback.image.hidden = true;
    fallback.image.removeAttribute("src");
    fallback.retry.disabled = true;
    elements.pdfPage.hidden = false;
    elements.pdfEmpty.hidden = true;
    elements.canvasHost.hidden = true;
    elements.overlay.hidden = true;
    setViewerStatus(`第 ${pageNo} 页渲染失败，正在加载图片回退…`);
    syncOverlayToolState();

    try {
        const response = await annotationApiFetch(
            `/annotations/documents/${encodeURIComponent(documentId)}/pages/${pageNo}`
        );
        if (!isActivePageRenderFallback(fallback, sequence)) {
            return;
        }
        if (!response.ok) {
            const detail = await responseErrorDetail(response);
            throw new Error(`页面图片接口返回 HTTP ${response.status}${detail ? `：${detail.slice(0, 180)}` : ""}`);
        }
        const payload = await response.json();
        const imageUrl = payload?.image_url;
        if (typeof imageUrl !== "string" || !/^data:image\/png;base64,/i.test(imageUrl)) {
            throw new Error("页面图片接口缺少有效的 data:image/png;base64 image_url。");
        }
        await new Promise((resolve, reject) => {
            const cleanup = () => {
                fallback.image.onload = null;
                fallback.image.onerror = null;
            };
            fallback.image.onload = () => {
                cleanup();
                resolve();
            };
            fallback.image.onerror = () => {
                cleanup();
                reject(new Error("页面图片加载失败。"));
            };
            fallback.image.src = imageUrl;
        });
        if (!isActivePageRenderFallback(fallback, sequence)) {
            return;
        }
        fallback.element.dataset.state = "ready";
        fallback.title.textContent = "页面图片回退";
        fallback.message.textContent = "PDF.js 渲染失败，当前仅显示页面图片；不能在此绘制标注，请重试渲染。";
        fallback.image.hidden = false;
        fallback.retry.disabled = false;
        setViewerStatus(`第 ${pageNo} 页渲染失败 · 图片回退（仅查看）`);
    } catch (error) {
        if (!isActivePageRenderFallback(fallback, sequence)) {
            return;
        }
        console.error("PDF page image fallback failed", error);
        fallback.element.dataset.state = "error";
        fallback.title.textContent = "页面图片回退加载失败";
        fallback.message.textContent = `${error.message} 请点击“重试渲染”重新加载页面。`;
        fallback.image.hidden = true;
        fallback.retry.disabled = false;
        setViewerStatus(`第 ${pageNo} 页渲染失败 · 图片回退不可用`);
    }
}

async function renderPage(pageNo) {
    if (!viewer?.pdf || !currentDocument || isRendering) {
        return false;
    }
    clearPageRenderFallback();
    const documentId = currentDocument.documentId;
    const targetPage = Math.min(currentDocument.pageCount, Math.max(1, Number(pageNo) || 1));
    const sequence = ++renderSequence;
    const renderGeneration = beginPromiseRender();
    currentPageHasText = true;
    elements.pdfPage.hidden = false;
    elements.pdfEmpty.hidden = true;
    setLoading(true, `正在渲染第 ${targetPage} 页…`);
    setViewerStatus(`第 ${targetPage} / ${currentDocument.pageCount} 页`);

    try {
        await viewer.renderPage(targetPage);
        if (sequence !== renderSequence) {
            return;
        }
        currentPage = targetPage;
        ensureSelectionForCurrentPage();
        renderDocumentTree();
        renderSelectedSpecimen();
        renderEvidencePanel();
        renderValidation();
        const pageSelect = document.querySelector("#page-select");
        if (pageSelect) {
            pageSelect.value = String(currentPage);
        }
        setViewerStatus(currentPageStatusMessage());
        return true;
    } catch (error) {
        if (sequence === renderSequence) {
            console.error("PDF page render failed", error);
            showToast(`页面渲染失败：${error.message}`, "error");
            await showPageRenderFallback(documentId, targetPage, sequence);
        }
        return false;
    } finally {
        endPromiseRender(renderGeneration);
        if (sequence === renderSequence) {
            setLoading(false);
        }
    }
}

async function renderScale(scale) {
    if (!viewer?.pdf || !currentDocument || isRendering || renderFallback) {
        return false;
    }
    const sequence = ++renderSequence;
    const renderGeneration = beginPromiseRender();
    setLoading(true, "正在缩放 PDF…");
    try {
        await viewer.setScale(scale);
        if (sequence !== renderSequence) {
            return false;
        }
        setViewerStatus(currentPageStatusMessage());
        return true;
    } catch (error) {
        if (sequence === renderSequence) {
            console.error("PDF scale render failed", error);
            setViewerStatus("缩放渲染失败");
            showToast(`缩放失败：${error.message}`, "error");
        }
        return false;
    } finally {
        endPromiseRender(renderGeneration);
        if (sequence === renderSequence) {
            setLoading(false);
        }
    }
}

async function renderFitWidth() {
    if (!viewer?.pdf || !currentDocument || isRendering || renderFallback) {
        return false;
    }
    const availableWidth = elements.pdfViewport.clientWidth - 48;
    const sequence = ++renderSequence;
    const renderGeneration = beginPromiseRender();
    setLoading(true, "正在调整 PDF 宽度…");
    try {
        await viewer.fitWidth(availableWidth);
        if (sequence !== renderSequence) {
            return false;
        }
        setViewerStatus(currentPageStatusMessage());
        return true;
    } catch (error) {
        if (sequence === renderSequence) {
            console.error("PDF fit-width render failed", error);
            setViewerStatus("适合宽度渲染失败");
            showToast(`适合宽度失败：${error.message}`, "error");
        }
        return false;
    } finally {
        endPromiseRender(renderGeneration);
        if (sequence === renderSequence) {
            setLoading(false);
        }
    }
}

function formatZipImportCounts(counts = {}) {
    const labels = {
        specimen_cards: "标本卡",
        evidence: "证据",
        geo_contexts: "地质上下文",
        regions: "区域",
        text_anchors: "文本锚点"
    };
    return Object.entries(counts)
        .map(([key, value]) => `${labels[key] || key} ${value}`)
        .join(" · ");
}

function formatZipImportDetail(detail) {
    if (typeof detail === "string") return detail;
    if (detail === null || detail === undefined) return "";
    try {
        return JSON.stringify(detail);
    } catch {
        return String(detail);
    }
}

function formatZipImportReport(report, { httpStatus, errorMessage = "" } = {}) {
    const parts = [`ZIP 导入：${report?.status || "错误"}`];
    if (Number.isInteger(httpStatus)) parts.push(`HTTP ${httpStatus}`);
    if (report?.document_id) parts.push(`文档 ${report.document_id}`);
    if (Number.isInteger(report?.revision)) parts.push(`revision ${report.revision}`);
    const counts = formatZipImportCounts(report?.counts || {});
    if (counts) parts.push(counts);
    const detail = formatZipImportDetail(report?.detail);
    if (detail) parts.push(`后端明细：${detail}`);
    if (errorMessage) parts.push(errorMessage);
    return parts.join(" · ");
}

function setZipImportStatus(message, state = "info") {
    elements.zipImportStatus.textContent = message;
    elements.zipImportStatus.dataset.state = state;
}

async function importAnnotatedDocument(event) {
    event.preventDefault();
    const file = elements.zipFileInput.files?.[0];
    if (!file) {
        setZipImportStatus("ZIP 导入：请先选择标注 ZIP 文件。", "error");
        showToast("请先选择一个标注 ZIP 文件。", "error");
        return;
    }
    if (!file.name.toLowerCase().endsWith(".zip")) {
        setZipImportStatus("ZIP 导入：仅支持 .zip 文件。", "error");
        showToast("仅支持 ZIP 文件。", "error");
        return;
    }

    let report = null;
    elements.zipImportButton.disabled = true;
    elements.zipFileInput.disabled = true;
    elements.zipImportButton.textContent = "导入中…";
    setZipImportStatus("ZIP 导入：正在准备…", "busy");

    try {
        report = await importAnnotatedZip(file, {
            onProgress({ message }) {
                setZipImportStatus(`ZIP 导入：${message}`, "busy");
            }
        });
        const outcome = report.status === "imported" ? "imported" : "skipped";
        setZipImportStatus(formatZipImportReport(report), "success");

        const result = await openDocument(report.document_id, {}, { preserveOnError: true });
        if (!result.opened) return;
        if (!result.rendered) {
            setViewerStatus("标注 ZIP 已导入，但首页渲染失败");
            showToast("标注 ZIP 已导入并打开，但首页渲染失败；请使用页面中的“重试渲染”。", "error");
        } else if (!result.stateLoaded) {
            setViewerStatus("标注 ZIP 已导入，但标注状态加载失败");
        } else {
            showToast(`标注 ZIP 已导入并打开（${outcome}）。`, "success");
        }
    } catch (error) {
        console.error("Annotated ZIP import failed", error);
        if (report) {
            const message = formatZipImportReport(report, {
                errorMessage: `打开文档失败：${error.message}`
            });
            setZipImportStatus(message, "error");
            showToast(message, "error");
            return;
        }
        const message = formatZipImportReport(error.report, {
            httpStatus: error.status,
            errorMessage: error.report ? "" : error.message
        });
        setZipImportStatus(message, "error");
        showToast(message, "error");
    } finally {
        elements.zipImportButton.disabled = false;
        elements.zipFileInput.disabled = false;
        elements.zipImportButton.textContent = "导入标注 ZIP";
    }
}

async function importDocument(event) {
    event.preventDefault();
    const operation = beginDocumentOperation();
    const file = elements.fileInput.files?.[0];
    if (!file) {
        showToast("请先选择一个 PDF 文件。", "error");
        return;
    }
    if (!file.name.toLowerCase().endsWith(".pdf")) {
        showToast("仅支持 PDF 文件。", "error");
        return;
    }

    evidencePopover?.close();
    let loadingNewDocument = false;
    elements.importButton.disabled = true;
    elements.importButton.textContent = "导入中…";
    setLoading(true, "正在上传 PDF 到标注库…");
    setViewerStatus("正在导入文档");

    try {
        const body = new FormData();
        body.append("file", file, file.name);
        const response = await annotationApiFetch("/annotations/documents", {
            method: "POST",
            body
        });
        if (!isCurrentDocumentOperation(operation)) return;
        if (!response.ok) {
            const detail = await responseErrorDetail(response);
            if (!isCurrentDocumentOperation(operation)) return;
            throw new Error(`文档接口返回 HTTP ${response.status}${detail ? `：${detail.slice(0, 180)}` : ""}`);
        }
        const payload = await response.json();
        if (!isCurrentDocumentOperation(operation)) return;
        if (typeof payload.document_id !== "string" || !payload.document_id) {
            throw new Error("文档接口响应缺少 document_id。");
        }

        resetRenderState();
        setLoading(true, "正在加载 PDF…");
        loadingNewDocument = true;
        await viewer.load(payload.document_id);
        if (!isCurrentDocumentOperation(operation)) return;
        currentDocument = {
            documentId: payload.document_id,
            title: typeof payload.title === "string" && payload.title.trim() ? payload.title.trim() : file.name,
            filename: typeof payload.filename === "string" && payload.filename ? payload.filename : file.name,
            pageCount: viewer.pdf.numPages
        };
        currentPage = 1;
        selectedSpecimenId = null;
        staleAnnotationDocuments.delete(currentDocument.documentId);
        annotationState = createEmptyState(currentDocument.documentId);
        annotationStateReady = false;
        setGeoContextBusy(false);
        saveSessionDocument(currentDocument);
        renderDocumentTree();
        updatePageControls();

        const stateLoaded = await loadAnnotationState();
        if (!isCurrentDocumentOperation(operation)) return;
        const rendered = await renderPage(1);
        if (!isCurrentDocumentOperation(operation)) return;
        if (!rendered) {
            showToast("PDF 已导入标注库，但首页渲染失败；请使用页面中的“重试渲染”。", "error");
        } else if (!stateLoaded) {
            setViewerStatus("PDF 已导入，但标注状态加载失败");
        } else {
            showToast("PDF 已导入标注库。", "success");
        }
    } catch (error) {
        if (!isCurrentDocumentOperation(operation)) return;
        console.error("PDF import failed", error);
        if (loadingNewDocument) {
            currentDocument = null;
            currentPage = 1;
            selectedSpecimenId = null;
            annotationState = createEmptyState();
            annotationStateReady = false;
            clearSessionDocument();
            viewer.clearPage();
            elements.pdfPage.hidden = true;
            elements.pdfEmpty.hidden = false;
            renderAnnotationState();
            updatePageControls();
        }
        setViewerStatus("文档导入失败");
        showToast(`导入失败：${error.message}`, "error");
    } finally {
        if (!isCurrentDocumentOperation(operation)) return;
        elements.importButton.disabled = false;
        elements.importButton.textContent = "导入 PDF";
        setLoading(false);
    }
}

function captureOpenDocumentSnapshot() {
    if (!currentDocument) return null;
    return {
        document: currentDocument,
        sessionDocument: readSessionDocument(),
        page: currentPage,
        selectedSpecimenId,
        annotationState,
        annotationStateReady,
        currentPageHasText,
        saveStatusMessage,
        saveStatusState
    };
}

async function restoreOpenDocumentSnapshot(snapshot) {
    if (!snapshot) return false;
    currentDocument = snapshot.document;
    currentPage = snapshot.page;
    selectedSpecimenId = snapshot.selectedSpecimenId;
    annotationState = snapshot.annotationState;
    annotationStateReady = snapshot.annotationStateReady;
    currentPageHasText = snapshot.currentPageHasText;
    saveStatusMessage = snapshot.saveStatusMessage;
    saveStatusState = snapshot.saveStatusState;
    if (snapshot.sessionDocument) {
        saveSessionDocument(snapshot.sessionDocument);
    } else {
        clearSessionDocument();
    }
    renderAnnotationState();
    renderSaveStatus();
    updatePageControls();
    try {
        await viewer.load(currentDocument.documentId);
        const rendered = await renderPage(currentPage);
        if (!rendered) throw new Error("原文档页面恢复失败。");
        return true;
    } catch (error) {
        console.error("Previous annotation document restore failed", error);
        return false;
    }
}

export async function openDocument(documentId, metadata = {}, options = {}) {
    if (typeof documentId !== "string" || documentId.trim() === "") {
        throw new TypeError("openDocument 需要非空 documentId。");
    }
    const preserveOnError = options.preserveOnError === true;
    const snapshot = preserveOnError ? captureOpenDocumentSnapshot() : null;
    const operation = beginDocumentOperation();
    evidencePopover?.close();
    resetRenderState();
    setLoading(true, "正在打开标注文档…");
    try {
        await viewer.load(documentId);
        if (!isCurrentDocumentOperation(operation)) return { opened: false };
        currentDocument = {
            documentId,
            title: typeof metadata.title === "string" && metadata.title ? metadata.title : metadata.filename,
            filename: typeof metadata.filename === "string" && metadata.filename ? metadata.filename : "已保存文档.pdf",
            pageCount: viewer.pdf.numPages
        };
        currentPage = 1;
        selectedSpecimenId = null;
        staleAnnotationDocuments.delete(documentId);
        annotationState = createEmptyState(documentId);
        annotationStateReady = false;
        setGeoContextBusy(false);
        saveSessionDocument(currentDocument);
        renderAnnotationState();
        updatePageControls();
        const stateLoaded = await loadAnnotationState();
        if (!isCurrentDocumentOperation(operation)) return { opened: false };
        const rendered = await renderPage(1);
        if (!isCurrentDocumentOperation(operation)) return { opened: false };
        if (preserveOnError && (!stateLoaded || !rendered)) {
            throw new Error(!rendered ? "首页渲染失败。" : "标注状态加载失败。");
        }
        return { opened: true, stateLoaded, rendered };
    } catch (error) {
        if (!isCurrentDocumentOperation(operation)) return { opened: false };
        console.error("Annotation document open failed", error);
        if (snapshot) {
            const restored = await restoreOpenDocumentSnapshot(snapshot);
            if (!restored) {
                showToast("新文档打开失败，且原文档视图恢复失败；请刷新页面重试。", "error");
            }
            throw error;
        }
        currentDocument = null;
        currentPage = 1;
        selectedSpecimenId = null;
        annotationState = createEmptyState();
        annotationStateReady = false;
        clearSessionDocument();
        viewer.clearPage();
        elements.pdfPage.hidden = true;
        elements.pdfEmpty.hidden = false;
        renderAnnotationState();
        updatePageControls();
        throw error;
    } finally {
        if (isCurrentDocumentOperation(operation)) setLoading(false);
    }
}

async function loadSavedDocument() {
    const saved = readSessionDocument();
    if (!saved) return;
    try {
        const result = await openDocument(saved.documentId, saved);
        if (!result.opened) return;
        if (!result.rendered) {
            setViewerStatus("已恢复 PDF，但首页渲染失败");
            showToast("已恢复标注文档，但首页渲染失败；请使用页面中的“重试渲染”。", "error");
        } else if (!result.stateLoaded) {
            setViewerStatus("已恢复 PDF，但标注状态加载失败");
        }
    } catch (error) {
        showToast(`恢复文档失败：${error.message}`, "error");
    }
}

function selectSpecimen(cardId) {
    if (!annotationState.specimen_cards[cardId]) {
        return;
    }
    selectedSpecimenId = cardId;
    annotationCanvas.setSelectedRegionId(annotationState.specimen_cards[cardId]?.region_id);
    annotationCanvas.renderRegions(Object.values(annotationState.regions));
    renderDocumentTree();
    renderSelectedSpecimen();
    renderEvidencePanel();
    renderValidation();
}

function selectTool(tool) {
    if (isRendering || renderFallback) {
        return;
    }
    if (textSelectionTimer) {
        clearTimeout(textSelectionTimer);
        textSelectionTimer = null;
    }
    currentTool = tool;
    if (annotationCanvas) {
        annotationCanvas.setTool(tool);
    } else {
        viewer?.setTool(tool);
    }
    syncOverlayToolState();
    for (const button of elements.toolButtons) {
        const active = button.dataset.tool === tool;
        button.classList.toggle("is-active", active);
        button.setAttribute("aria-pressed", String(active));
    }
    if (tool === "rect") {
        setViewerStatus(currentPageHasText
            ? "框选工具：在 PDF 页面上拖动鼠标创建标本卡"
            : "框选工具：创建标本卡，并可手动录入文本证据（低可信）");
    } else if (tool === "chart") {
        setViewerStatus("图表工具：在 PDF 页面上拖动选择图表区域");
    } else if (tool === "text") {
        setViewerStatus(currentPageHasText
            ? "文本工具：在 PDF 文本层上拖动选择文字，或单击文本片段"
            : viewer?.ocrStatus === "ready"
                ? "文本工具：点击 OCR 文本片段创建证据"
                : "文本工具：在 PDF 页面上拖动框选后手动录入文本（低可信）");
    } else if (currentDocument) {
        setViewerStatus(currentPageStatusMessage());
    }
}

function selectEvidenceView(viewName) {
    currentEvidenceView = viewName;
    for (const button of elements.evidenceButtons) {
        const active = button.dataset.evidenceView === viewName;
        button.classList.toggle("is-active", active);
        button.setAttribute("aria-pressed", String(active));
    }
    renderEvidencePanel();
}

function runExclusive(task) {
    const result = eventQueue.then(task);
    eventQueue = result.catch(() => {});
    return result;
}

function captureDocumentSession() {
    if (!currentDocument) {
        return null;
    }
    return {
        document: currentDocument,
        state: annotationState,
        ready: annotationStateReady
    };
}

function isSameDocumentState(session, state) {
    return Boolean(
        session?.document
        && session.state === state
        && state?.document_id === session.document.documentId
    );
}

function isCurrentDocumentSession(session) {
    return isSameDocumentSessionState(session)
        && currentDocument === session.document
        && annotationState === session.state;
}

function isSameDocumentSessionState(session) {
    return isSameDocumentState(session, session?.state);
}

function isRetryableEventHttpStatus(status) {
    return RETRYABLE_EVENT_HTTP_STATUSES.has(status) || status >= 500;
}

function updateSessionRevisionFromError(session, error) {
    const state = session?.state;
    if (isSameDocumentSessionState(session)
        && Number.isInteger(error?.revision)
        && error.revision >= state.revision) {
        state.revision = error.revision;
    }
}

function cloneAnnotationValue(value) {
    if (typeof globalThis.structuredClone === "function") {
        return globalThis.structuredClone(value);
    }
    return JSON.parse(JSON.stringify(value));
}

function restoreAnnotationStateInPlace(target, snapshot) {
    for (const key of Object.keys(target)) {
        delete target[key];
    }
    Object.assign(target, cloneAnnotationValue(snapshot));
}

function rejectedEventInfos(diagnostic) {
    if (Array.isArray(diagnostic?.rejected_events) && diagnostic.rejected_events.length > 0) {
        return diagnostic.rejected_events;
    }
    return diagnostic?.permanent === true && diagnostic?.event_id ? [diagnostic] : [];
}

function diagnosticChain(diagnostic) {
    const diagnostics = [];
    const seen = new Set();
    let current = diagnostic;
    while (current && !seen.has(current)) {
        seen.add(current);
        diagnostics.push(current);
        current = current.previous_diagnostic;
    }
    return diagnostics;
}

function rejectedEventsForDocument(diagnostic, documentId) {
    const rejected = new Map();
    for (const item of diagnosticChain(diagnostic)) {
        for (const event of rejectedEventInfos(item)) {
            if (event.document_id && event.document_id !== documentId) continue;
            rejected.set(event.event_id, event);
        }
    }
    return [...rejected.values()];
}

function serverRevisionForDiagnostic(diagnostic, documentId) {
    const revisions = rejectedEventsForDocument(diagnostic, documentId)
        .map((item) => item.server_revision)
        .filter(Number.isInteger);
    if (Number.isInteger(diagnostic?.server_revision)
        && (!diagnostic.document_id || diagnostic.document_id === documentId)) {
        revisions.push(diagnostic.server_revision);
    }
    return revisions.length > 0 ? Math.max(...revisions) : null;
}

function markRejectedEventRecords(diagnostic) {
    const rejectedIds = new Set(diagnosticChain(diagnostic)
        .flatMap((item) => rejectedEventInfos(item))
        .map((item) => item.event_id));
    for (const eventId of rejectedIds) {
        const record = annotationEventRecords.get(eventId);
        if (record) record.status = "rejected";
    }
    for (const item of diagnosticChain(diagnostic)) {
        for (const event of rejectedEventInfos(item)) {
            if (event.document_id) discardBackfillDraftSnapshots(event.document_id, [event.event_id]);
        }
    }
}

function markRejectedEventRecordsRecovered(documentId) {
    for (const record of annotationEventRecords.values()) {
        if (record.event.document_id === documentId && record.status === "rejected") {
            record.status = "recovered";
        }
    }
}

function markSyncedEventRecords(synced) {
    for (const item of Array.isArray(synced) ? synced : []) {
        const record = annotationEventRecords.get(item.event_id);
        if (record && record.status !== "rejected") {
            record.status = "synced";
            record.revision = item.revision;
        }
    }
}

function hasUnresolvedRejectedEvents(documentId) {
    return [...annotationEventRecords.values()]
        .some((record) => record.event.document_id === documentId && record.status === "rejected");
}

function hasDocumentSyncDiagnostic(documentId, diagnostic = localStore?.diagnostics()) {
    return diagnosticChain(diagnostic).some((item) =>
        !item.document_id || item.document_id === documentId);
}

function hasBlockingSyncDiagnostic(documentId, diagnostic = localStore?.diagnostics()) {
    return diagnosticChain(diagnostic).some((item) =>
        (!item.document_id || item.document_id === documentId)
        && (item.permanent === true || item.code === "stale_revision"))
        || hasUnresolvedRejectedEvents(documentId);
}

function canClaimAnnotationSaved(documentId) {
    const status = localStore?.status();
    const diagnostic = localStore?.diagnostics();
    const savedOrOtherDocumentError = status === "saved"
        || settledAnnotationDocuments.has(documentId)
        || (status === "error" && !hasDocumentSyncDiagnostic(documentId, diagnostic));
    return savedOrOtherDocumentError && !hasBlockingSyncDiagnostic(documentId, diagnostic);
}

function cleanupConfirmedEventRecords(documentId) {
    if (hasUnresolvedRejectedEvents(documentId)) return;
    for (const [eventId, record] of annotationEventRecords) {
        if (record.event.document_id === documentId
            && (record.status === "synced" || record.status === "recovered")) {
            annotationEventRecords.delete(eventId);
        }
    }
}

async function recoverRejectedEventState(session, diagnostic, synced = []) {
    const documentId = session.document.documentId;
    markRejectedEventRecords(diagnostic);
    const records = [...annotationEventRecords.values()]
        .filter((record) => record.event.document_id === documentId)
        .sort((left, right) => left.sequence - right.sequence);
    const rejectedRecords = records.filter((record) => record.status === "rejected");
    if (rejectedRecords.length === 0 || !localStore.readCachedState(documentId)) return null;

    const baselineRecord = rejectedRecords[0];
    const baseline = cloneAnnotationValue(baselineRecord.beforeState);
    const syncedRevisions = (Array.isArray(synced) ? synced : [])
        .filter((item) => item.document_id === documentId && Number.isInteger(item.revision))
        .map((item) => item.revision);
    const latestSyncedRevision = Math.max(0, ...syncedRevisions);
    const serverRevision = serverRevisionForDiagnostic(diagnostic, documentId) ?? 0;
    const revisionFloorAtStart = annotationRevisionFloors.get(documentId) || 0;
    let authoritativeState = null;
    if (diagnostic.allow_authoritative_refresh === true
        && serverRevision > baseline.revision
        && revisionFloorAtStart < serverRevision) {
        try {
            authoritativeState = await fetchServerAnnotationState(documentId);
        } catch {
            // 无法读取权威快照时保留旧确认快照，并在下方标记需要刷新。
        }
    }
    if (authoritativeState && latestSyncedRevision > authoritativeState.revision) {
        authoritativeState = null;
    }
    const pendingEvents = await localStore.pending(documentId);
    const pendingIds = new Set(pendingEvents.map((event) => event.event_id));
    const syncedIds = new Set((Array.isArray(synced) ? synced : [])
        .filter((item) => item.document_id === documentId)
        .map((item) => item.event_id));
    const confirmedState = cloneAnnotationValue(authoritativeState || baseline);
    const uiState = cloneAnnotationValue(authoritativeState || baseline);
    let hasPending = false;
    let hasDependentPending = false;
    let hasUnconfirmedRecords = false;
    let cacheable = true;

    for (const record of records) {
        if (record.sequence <= baselineRecord.sequence) {
            if (pendingIds.has(record.event.event_id)) cacheable = false;
            continue;
        }
        if (record.status === "rejected" || record.status === "recovered") continue;
        if (pendingIds.has(record.event.event_id)) {
            replayAnnotationEvents(uiState, [record.event]);
            hasPending = true;
            if (record.event.base_revision > baselineRecord.beforeState.revision) {
                hasDependentPending = true;
            }
        } else if (record.status === "synced" || syncedIds.has(record.event.event_id)) {
            if (!authoritativeState) {
                replayAnnotationEvents(confirmedState, [record.event]);
                replayAnnotationEvents(uiState, [record.event]);
            }
            record.status = "synced";
        } else {
            hasUnconfirmedRecords = true;
        }
    }

    confirmedState.revision = Math.max(confirmedState.revision, ...syncedRevisions);
    const revisionFloor = annotationRevisionFloors.get(documentId) || 0;
    const serverRevisionAhead = serverRevision > confirmedState.revision && !authoritativeState;
    const preserveCurrentRevision = hasPending || hasUnconfirmedRecords || !cacheable;
    uiState.revision = Math.max(
        uiState.revision,
        confirmedState.revision,
        revisionFloor,
        preserveCurrentRevision ? session.state.revision : 0
    );

    for (const record of rejectedRecords) record.status = "recovered";
    return {
        confirmedState,
        uiState,
        hasPending,
        cacheable,
        serverRevisionAhead,
        requiresRefresh: hasDependentPending || !cacheable || (serverRevisionAhead && revisionFloor < serverRevision)
    };
}

function syncErrorForCaller(error) {
    const diagnostic = error?.diagnostic || {};
    const wrapped = new Error(diagnostic.message || error?.message || "标注事件同步失败。");
    wrapped.name = error?.name || "AnnotationSyncError";
    wrapped.code = diagnostic.code || error?.code || "sync_failed";
    wrapped.diagnostic = diagnostic;
    wrapped.cause = error;
    if (Number.isInteger(diagnostic.server_revision)) {
        wrapped.revision = diagnostic.server_revision;
    } else if (Number.isInteger(error?.revision)) {
        wrapped.revision = error.revision;
    }
    return wrapped;
}

function scheduleAnnotationFlushRetry() {
    window.setTimeout(() => {
        void localStore.flush().catch(() => {});
    }, 0);
}

function annotationInteractionActive() {
    return Boolean(viewer?.drawing || annotationCanvas?.isTransforming?.());
}

function scheduleAnnotationStateReconcile(delay = 0) {
    if (syncReconcileScheduled) return;
    syncReconcileScheduled = true;
    window.setTimeout(() => {
        syncReconcileScheduled = false;
        void reconcileAnnotationStateAfterSync();
    }, delay);
}

async function sendPrebuiltAnnotationEvent(session, event, { onEnqueued } = {}) {
    if (!isSameDocumentSessionState(session) || !session.ready) {
        throw new Error("标注状态尚未加载，无法保存。");
    }
    if (isAnnotationStateStale(event.document_id)) {
        throw new Error("当前文档存在 revision 冲突，请先刷新核对后再保存。");
    }
    const state = session.state;
    const rollbackSnapshot = cloneAnnotationValue(state);
    await localStore.enqueue(event, state);
    settledAnnotationDocuments.delete(event.document_id);
    annotationMutationSequence += 1;
    rejectionStatusDocuments.delete(event.document_id);
    annotationEventRecords.set(event.event_id, {
        event: cloneAnnotationValue(event),
        beforeState: rollbackSnapshot,
        sequence: annotationMutationSequence,
        status: "pending"
    });
    if (typeof onEnqueued === "function") await onEnqueued(event);
    if (!isSameDocumentState(session, state)) {
        throw new Error("文档会话状态已改变，本地事件未继续同步。");
    }

    let synced = [];
    try {
        synced = await localStore.flush();
    } catch (cause) {
        const diagnostic = cause?.diagnostic || {};
        if (diagnostic.document_id && diagnostic.document_id !== event.document_id) {
            if (diagnostic.code === "stale_revision") markAnnotationStateStale(diagnostic.document_id);
            if (isCurrentDocumentSession(session)) {
                setSaveStatus("自动保存：其它文档同步失败，当前修改仍保存在本地", "offline");
            }
            return { ok: true, revision: state.revision, queued: true, diagnostic };
        }
        if (diagnostic.code === "stale_revision") {
            discardBackfillDraftSnapshotsForDiagnostic(event.document_id, diagnostic);
            markAnnotationStateStale(event.document_id);
            if (Number.isInteger(diagnostic.server_revision)) {
                state.revision = Math.max(state.revision, diagnostic.server_revision);
            }
            if (isCurrentDocumentSession(session)) {
                renderAnnotationState();
                setSaveStatus("自动保存：revision 冲突，草稿已保留，请刷新核对", "error");
            }
            throw syncErrorForCaller(cause);
        }
        if (diagnostic.permanent === true) {
            markRejectedEventRecords(diagnostic);
            const currentEventRejected = rejectedEventInfos(diagnostic)
                .some((item) => item.event_id === event.event_id);
            const currentEventSynced = (Array.isArray(cause?.synced) ? cause.synced : [])
                .some((item) => item.event_id === event.event_id && item.document_id === event.document_id);
            if (!currentEventRejected && !currentEventSynced && !cause.retryScheduled) {
                scheduleAnnotationFlushRetry();
            }
            if (currentEventRejected) {
                restoreAnnotationStateInPlace(state, rollbackSnapshot);
                if (Number.isInteger(diagnostic.server_revision)) {
                    state.revision = Math.max(state.revision, diagnostic.server_revision);
                    noteAnnotationRevisionFloor(event.document_id, diagnostic.server_revision);
                }
                if (isCurrentDocumentSession(session)) {
                    renderAnnotationState();
                    setSaveStatus("自动保存：事件被拒绝，已回滚本地修改", "error");
                }
                throw syncErrorForCaller(cause);
            }
            markSyncedEventRecords(cause?.synced);
            for (const item of Array.isArray(cause?.synced) ? cause.synced : []) {
                if (item.document_id === event.document_id && Number.isInteger(item.revision)) {
                    state.revision = Math.max(state.revision, item.revision);
                }
            }
            if (isCurrentDocumentSession(session)) {
                renderAnnotationState();
                setSaveStatus(currentEventSynced
                    ? "自动保存：当前事件已确认；同批拒绝仍在核对"
                    : "自动保存：修改已保存在本地待同步", currentEventSynced ? "error" : "offline");
            }
            return {
                ok: true,
                revision: state.revision,
                queued: !currentEventSynced,
                diagnostic
            };
        }
        if (isCurrentDocumentSession(session)) {
            renderAnnotationState();
            setSaveStatus("自动保存：离线，修改已保存到本地待同步", "offline");
        }
        return { ok: true, revision: state.revision, queued: true, diagnostic };
    }

    const flushDiagnostic = localStore.diagnostics();
    if (flushDiagnostic?.code === "stale_revision"
        && (!flushDiagnostic.document_id || flushDiagnostic.document_id === event.document_id)) {
        markAnnotationStateStale(event.document_id);
        if (Number.isInteger(flushDiagnostic.server_revision)) {
            state.revision = Math.max(state.revision, flushDiagnostic.server_revision);
        }
        if (isCurrentDocumentSession(session)) {
            renderAnnotationState();
            setSaveStatus("自动保存：revision 冲突，草稿已保留，请刷新核对", "error");
        }
        throw syncErrorForCaller({ diagnostic: flushDiagnostic });
    }

    const currentEventConfirmed = (Array.isArray(synced) ? synced : [])
        .some((item) => item.event_id === event.event_id && item.document_id === event.document_id);
    if (!currentEventConfirmed) {
        if (isCurrentDocumentSession(session)) {
            renderAnnotationState();
            setSaveStatus("自动保存：修改已保存在本地待同步", "offline");
        }
        return { ok: true, revision: state.revision, queued: true, diagnostic: flushDiagnostic };
    }

    markSyncedEventRecords(synced);
    for (const item of Array.isArray(synced) ? synced : []) {
        if (item.document_id === event.document_id && Number.isInteger(item.revision)) {
            state.revision = Math.max(state.revision, item.revision);
        }
    }
    const blockingDiagnostic = hasBlockingSyncDiagnostic(event.document_id, flushDiagnostic);
    try {
        const remaining = await localStore.pending(event.document_id);
        if (remaining.length === 0
            && !blockingDiagnostic
            && !isAnnotationStateStale(event.document_id)) {
            settledAnnotationDocuments.add(event.document_id);
            await localStore.confirmCachedState(state);
            clearAnnotationRevisionFloorIfConfirmed(event.document_id, state.revision);
            cleanupConfirmedEventRecords(event.document_id);
        }
    } catch (error) {
        console.error("Local annotation confirmation failed", error);
    }
    if (isCurrentDocumentSession(session)) {
        renderAnnotationState();
        if (blockingDiagnostic) {
            setSaveStatus("自动保存：当前事件已确认；同批同步仍需核对", "error");
        } else if (canClaimAnnotationSaved(event.document_id)) {
            setSaveStatus(`自动保存：已保存（revision ${state.revision}）`, "saved");
        } else {
            setSaveStatus("自动保存：当前事件已确认；其它修改仍待同步", "offline");
        }
    }
    return {
        ok: true,
        revision: state.revision,
        queued: false,
        diagnostic: blockingDiagnostic ? flushDiagnostic : undefined
    };
}

async function fetchTableDefinitions(documentId) {
    const response = await annotationApiFetch(`/annotations/documents/${encodeURIComponent(documentId)}/tables`, { cache: "no-store" });
    if (!response.ok) {
        const detail = await responseErrorDetail(response);
        throw new Error(`表格定义接口返回 HTTP ${response.status}${detail ? `：${detail.slice(0, 180)}` : ""}`);
    }
    return response.json();
}

async function previewTableCell({ pageNo, bbox }) {
    if (!currentDocument) throw new Error("请先打开文档。");
    if (currentPage !== pageNo) {
        const rendered = await renderPage(pageNo);
        if (!rendered) throw new Error(`第 ${pageNo} 页渲染失败。`);
    }
    if (!annotationCanvas.highlightEvidence({ region: { normalized_bbox: bbox } })) {
        throw new Error("无法高亮单元格。");
    }
}

async function sendPrebuiltAnnotationBatch(events) {
    if (!Array.isArray(events) || events.length === 0) {
        throw new TypeError("表格批量事件不能为空。");
    }
    const session = captureDocumentSession();
    if (!session?.ready) throw new Error("标注状态尚未加载，无法保存。");
    const documentId = session.document.documentId;
    if (isAnnotationStateStale(documentId)) {
        throw new Error("当前文档存在 revision 冲突，请先刷新核对后再保存。");
    }
    const baseRevision = session.state.revision;
    for (const [index, event] of events.entries()) {
        if (event.document_id !== documentId) throw new Error("批量事件必须属于当前文档。");
        if (event.base_revision !== baseRevision + index) {
            throw new Error("批量事件 base_revision 必须从当前 revision 连续递增。");
        }
    }
    if ((await localStore.pending(documentId)).length > 0) {
        throw new Error("当前文档仍有待同步事件，请稍后重试。");
    }

    const response = await annotationApiFetch("/annotations/events/batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ events })
    });
    if (!response.ok) {
        const detail = await responseErrorDetail(response);
        if (response.status === 409) markAnnotationStateStale(documentId);
        throw new Error(`批量保存失败（HTTP ${response.status}）${detail ? `：${detail.slice(0, 180)}` : ""}`);
    }
    const payload = await response.json();
    if (payload?.ok !== true
        || !Array.isArray(payload.results)
        || payload.results.length !== events.length
        || payload.results.some((item) => item?.ok !== true)) {
        throw new Error("批量保存响应不完整，未更新本地状态。");
    }
    if (!isCurrentDocumentSession(session)) {
        return { revision: payload.revision, documentId, applied: false };
    }

    for (const event of events) applyAnnotationEvent(session.state, event);
    session.state.revision = payload.revision;
    settledAnnotationDocuments.add(documentId);
    await localStore.confirmCachedState(session.state);
    renderAnnotationState();
    setSaveStatus(`自动保存：已保存 ${events.length / 2} 个表格单元格（revision ${session.state.revision}）`, "saved");
    return { revision: session.state.revision, documentId, applied: true };
}

async function saveTableAnnotationPlans(buildEvents) {
    return runExclusive(async () => {
        const session = captureDocumentSession();
        if (!session?.ready) throw new Error("请先打开文档并等待标注状态加载。");
        const documentId = session.document.documentId;
        await localStore.flush();
        if (!isCurrentDocumentSession(session)) throw new Error("文档会话已改变，请重试。");
        if ((await localStore.pending(documentId)).length > 0) {
            throw new Error("当前文档仍有待同步事件，请稍后重试。");
        }
        if (isAnnotationStateStale(documentId)) {
            throw new Error("当前文档存在 revision 冲突，请先刷新核对后再保存。");
        }
        const built = await buildEvents(session.state.revision);
        if (built.events.length > 0) await sendPrebuiltAnnotationBatch(built.events);
        if (isCurrentDocumentSession(session)) renderAnnotationState();
        return { saved: built.events.length / 2, skipped: built.skipped };
    });
}

async function sendAnnotationEvent(session, { aggregateType, aggregateId, operation, payload, onEnqueued }) {
    const event = {
        event_id: createId("e"),
        document_id: session.document.documentId,
        aggregate_type: aggregateType,
        aggregate_id: aggregateId,
        operation,
        payload,
        base_revision: session.state.revision,
        timestamp: new Date().toISOString()
    };
    const result = await sendPrebuiltAnnotationEvent(session, event, { onEnqueued });
    return { ...result, event_id: event.event_id };
}

function dispatchAnnotationEvent(event, session = captureDocumentSession()) {
    if (!session) {
        throw new Error("当前没有可保存的文档会话。");
    }
    return runExclusive(() => {
        if (typeof event.guard === "function" && !event.guard()) {
            return { ok: false, code: "blocked" };
        }
        return sendAnnotationEvent(session, { ...event, onEnqueued: event.onEnqueued });
    });
}

function manualTextSelectionFromRegion(region) {
    return {
        ...region,
        page_no: region.pageNo,
        text: "",
        char_start: 0,
        char_end: 0,
        normalized_bbox: region.normalizedBbox,
        pdf_bbox: region.pdfBbox,
        source_kind: "ocr",
        manual: true,
        lowConfidence: true
    };
}

function openEvidencePopover(mode, selection, specimenId = selectedSpecimenId) {
    const session = captureDocumentSession();
    if (!session?.ready) {
        showToast("标注状态尚未加载，无法创建证据。", "error");
        return false;
    }
    const card = specimenId ? session.state.specimen_cards[specimenId] : null;
    if (!card && mode === "text") {
        showToast("请先创建并选择标本卡，再添加文本证据。", "error");
        return false;
    }
    const pageNo = selection.page_no ?? selection.pageNo;
    const target = {
        specimen_id: card?.id || ""
    };
    const geometry = { ...selection, ...target, page_no: pageNo, pageNo };
    evidencePopover.open({
        mode,
        geometry,
        text: mode === "text" ? geometry : target,
        saveContext: {
            session,
            page_no: pageNo,
            specimen_id: target.specimen_id
        }
    });
    const dialog = evidencePopover.dialog;
    dialog?.addEventListener("close", () => {
        if (isCurrentDocumentSession(session)) {
            annotationCanvas.renderRegions(Object.values(session.state.regions));
        }
    }, { once: true });
    return true;
}

function handleTextSelection(selection) {
    if (currentTool !== "text" || !currentDocument) {
        return;
    }
    if (textSelectionTimer) {
        clearTimeout(textSelectionTimer);
    }
    const documentId = currentDocument.documentId;
    const pageNo = selection.page_no || selection.pageNo;
    textSelectionTimer = setTimeout(() => {
        textSelectionTimer = null;
        if (currentTool === "text"
            && currentDocument?.documentId === documentId
            && currentPage === pageNo) {
            openEvidencePopover("text", selection);
        }
    }, 50);
}

async function sendSpecimenCardCreate(session, regionId, pageId) {
    const specimenId = createId("s");
    const payload = {
        document_id: session.document.documentId,
        page_id: pageId,
        region_id: regionId,
        scale_unit: "μm",
        image_verified: false
    };
    await sendAnnotationEvent(session, {
        aggregateType: "specimen_card",
        aggregateId: specimenId,
        operation: "create",
        payload
    }, { maxAttempts: SPECIMEN_CARD_CREATE_MAX_ATTEMPTS });
    return { specimenId, payload };
}

async function compensateEvidenceDependencies(session, created) {
    const failures = [];
    for (const item of [...created].reverse()) {
        try {
            await sendAnnotationEvent(session, {
                aggregateType: item.aggregateType,
                aggregateId: item.aggregateId,
                operation: "delete",
                payload: {}
            });
            if (isSameDocumentSessionState(session)) {
                delete session.state[item.collection][item.aggregateId];
            }
        } catch (error) {
            updateSessionRevisionFromError(session, error);
            failures.push({
                aggregateType: item.aggregateType,
                aggregateId: item.aggregateId,
                operation: "delete",
                revision: error.revision,
                message: error.message
            });
        }
    }
    if (failures.length > 0) {
        const message = failures.map((failure) => `${failure.aggregateType} ${failure.aggregateId}: ${failure.message}`).join("；");
        const error = new Error(`证据保存失败，依赖补偿未完成：${message}`);
        error.name = "AnnotationCompensationError";
        error.documentId = session.document.documentId;
        error.revision = session.state.revision;
        error.failures = failures;
        throw error;
    }
}

async function handleEvidenceSave(event, context) {
    const saveContext = context.saveContext || {};
    const session = saveContext.session || captureDocumentSession();
    if (!session?.ready) {
        throw new Error("标注状态尚未加载，无法保存证据。");
    }
    const state = session.state;
    const sourceSelection = context.mode === "text" ? context.text : context.geometry;
    const pageNo = saveContext.page_no ?? sourceSelection.page_no ?? sourceSelection.pageNo;
    const selection = { ...sourceSelection, page_no: pageNo, pageNo };
    const specimenId = saveContext.specimen_id
        ?? context.geometry?.specimen_id
        ?? context.text?.specimen_id
        ?? "";
    let card = specimenId ? state.specimen_cards[specimenId] : null;
    if (specimenId && !card) {
        throw new Error("打开时的标本卡已失效，请重新选择标本卡。");
    }
    if (!card && context.mode === "text") {
        throw new Error("当前标本卡已失效，请重新选择标本卡。");
    }

    const payload = { ...event.payload };
    if (card) {
        payload.specimen_id = card.id;
    }
    if (context.attachment === "specimen") {
        delete payload.geo_context_id;
    }

    setSaveStatus("自动保存：正在保存证据…", "saving");
    const created = [];
    let evidenceCreated = false;
    let backfillError = null;
    try {
        await runExclusive(async () => {
            if (context.mode === "text") {
                const anchorId = createId("ta");
                const anchorText = String(selection.text || payload.value_json || "");
                const bbox = selection.normalized_bbox || selection.normalizedBbox || selection.bbox_json;
                const anchorPayload = {
                    page_id: pageIdFor(pageNo),
                    text: anchorText,
                    char_start: Number.isInteger(selection.char_start) ? selection.char_start : 0,
                    char_end: Number.isInteger(selection.char_end) ? selection.char_end : anchorText.length,
                    bbox_json: bbox,
                    source_kind: selection.source_kind === "ocr" ? "ocr" : "pdf_text"
                };
                if (selection.manual) {
                    Object.assign(anchorPayload, {
                        manual: true,
                        low_confidence: true,
                        confidence: 0
                    });
                } else if (Number.isFinite(Number(selection.confidence))) {
                    anchorPayload.confidence = Number(selection.confidence);
                }
                const anchorIssues = validateTextAnchor(anchorPayload, anchorId);
                if (anchorIssues.length > 0) {
                    throw new Error(anchorIssues.map((issue) => issue.message).join("；"));
                }
                await sendAnnotationEvent(session, {
                    aggregateType: "text_anchor",
                    aggregateId: anchorId,
                    operation: "create",
                    payload: anchorPayload
                }, { maxAttempts: SPECIMEN_CARD_CREATE_MAX_ATTEMPTS });
                if (!isSameDocumentState(session, state)) {
                    throw new Error("文档会话状态已改变，文本锚点响应未写回。");
                }
                state.text_anchors[anchorId] = { id: anchorId, ...anchorPayload };
                created.push({ aggregateType: "text_anchor", aggregateId: anchorId, collection: "text_anchors" });
                payload.text_anchor_id = anchorId;
                if (selection.manual) {
                    payload.source_note = `低可信手动录入（无可用文本层/OCR）：${payload.value_json}`;
                }
            } else {
                const regionId = createId("r");
                const regionPayload = buildRegionPayload(selection);
                await sendAnnotationEvent(session, {
                    aggregateType: "region",
                    aggregateId: regionId,
                    operation: "create",
                    payload: regionPayload
                }, { maxAttempts: SPECIMEN_CARD_CREATE_MAX_ATTEMPTS });
                if (!isSameDocumentState(session, state)) {
                    throw new Error("文档会话状态已改变，区域响应未写回。");
                }
                state.regions[regionId] = { id: regionId, ...regionPayload };
                created.push({ aggregateType: "region", aggregateId: regionId, collection: "regions" });
                payload.region_id = regionId;

                if (!card) {
                    const createdCard = await sendSpecimenCardCreate(session, regionId, pageIdFor(pageNo));
                    if (!isSameDocumentState(session, state)) {
                        throw new Error("文档会话状态已改变，标本卡响应未写回。");
                    }
                    state.specimen_cards[createdCard.specimenId] = {
                        id: createdCard.specimenId,
                        ...createdCard.payload
                    };
                    created.push({
                        aggregateType: "specimen_card",
                        aggregateId: createdCard.specimenId,
                        collection: "specimen_cards"
                    });
                    card = state.specimen_cards[createdCard.specimenId];
                    payload.specimen_id = card.id;
                    if (isCurrentDocumentSession(session)) {
                        selectedSpecimenId = card.id;
                    }
                }
            }

            const evidenceIssues = validateEvidencePayload(payload, state, event.aggregateId);
            if (evidenceIssues.length > 0) {
                throw new Error(evidenceIssues.map((issue) => issue.message).join("；"));
            }
            await sendAnnotationEvent(session, {
                aggregateType: "evidence",
                aggregateId: event.aggregateId,
                operation: "create",
                payload
            }, { maxAttempts: SPECIMEN_CARD_CREATE_MAX_ATTEMPTS });
            if (!isSameDocumentState(session, state)) {
                throw new Error("文档会话状态已改变，证据响应未写回。");
            }
            state.evidence[event.aggregateId] = { id: event.aggregateId, ...payload };
            evidenceCreated = true;
        });

        const backfill = evidenceCreated && card && isSameDocumentState(session, state)
            ? buildEvidenceBackfillPatch(payload, state.specimen_cards[card.id], state.geo_contexts, { createId })
            : null;
        if (backfill) {
            let backfillDrafts = [];
            try {
                if (!state.specimen_cards[card.id]) {
                    throw new Error("标本卡已失效，无法回填标本检查器。");
                }
                backfillDrafts = captureInputDraftsForFields(
                    session.document.documentId,
                    card.id,
                    backfill.draftFields
                );
                const result = await dispatchAnnotationEvent({
                    aggregateType: "specimen_card",
                    aggregateId: card.id,
                    operation: "update",
                    payload: backfill.patch,
                    onEnqueued: async (queuedEvent) => {
                        const persisted = persistBackfillDraftSnapshots(
                            session.document.documentId,
                            queuedEvent.event_id,
                            backfillDrafts
                        );
                        if (!persisted && backfillDrafts.length > 0) {
                            const blocked = await blockInputDrafts(backfillDrafts);
                            throw new Error(blocked
                                ? "无法持久化回填草稿关联，旧草稿已阻止同步；请检查浏览器存储后刷新核对。"
                                : "无法持久化回填草稿关联，且旧草稿阻止状态保存失败；请保持页面打开并检查浏览器存储。");
                        }
                    }
                }, session);
                state.specimen_cards[card.id] = {
                    ...state.specimen_cards[card.id],
                    ...backfill.patch,
                    id: card.id
                };
                if (result?.event_id) {
                    const record = annotationEventRecords.get(result.event_id);
                    if (record) record.inputDraftsToClearAfterSync = backfillDrafts;
                    if (result?.queued === false) {
                        const cleared = await clearInputDraftSnapshots(backfillDrafts);
                        if (!cleared && hasUnclearedBackfillSnapshot(backfillDrafts)) {
                            const blocked = await blockInputDrafts(backfillDrafts);
                            throw new Error(blocked
                                ? "回填草稿清理失败，旧草稿已阻止同步；请检查浏览器存储后刷新核对。"
                                : "回填草稿清理失败，且旧草稿阻止状态保存失败；请保持页面打开。");
                        }
                        discardBackfillDraftSnapshots(session.document.documentId, [result.event_id]);
                    }
                }
            } catch (error) {
                backfillError = error;
                updateSessionRevisionFromError(session, error);
                if (error?.diagnostic?.permanent === true) {
                    await blockInputDrafts(backfillDrafts);
                }
            }
        }

        if (isCurrentDocumentSession(session)) {
            renderAnnotationState();
            if (backfillError) {
                setSaveStatus("自动保存：证据已保存，但标本字段回填失败", "error");
                showToast("证据已保存，但标本检查器回填失败；请检查右侧对应字段。", "error");
            } else if (hasBlockingSyncDiagnostic(session.document.documentId)) {
                setSaveStatus("自动保存：证据修改已保留；同批同步仍需核对", "error");
            } else if (!canClaimAnnotationSaved(session.document.documentId)) {
                setSaveStatus("自动保存：证据修改已保存在本地待同步", "offline");
            } else {
                setSaveStatus(`自动保存：已保存（revision ${state.revision}）`, "saved");
                showToast("证据已保存。", "success");
            }
        }
    } catch (error) {
        updateSessionRevisionFromError(session, error);
        if (!evidenceCreated) {
            try {
                await compensateEvidenceDependencies(session, created);
            } catch (compensationError) {
                updateSessionRevisionFromError(session, compensationError);
                error.message = `${error.message}；${compensationError.message}`;
                error.compensationError = compensationError;
            }
        }
        console.error("Evidence save failed", error);
        if (isCurrentDocumentSession(session)) {
            renderAnnotationState();
            setSaveStatus("自动保存：保存失败", "error");
            showToast(`证据保存失败：${error.message}`, "error");
        }
        throw error;
    }
}

async function handleRegionResize(region) {
    const session = captureDocumentSession();
    if (!session?.ready || !region?.id) {
        return;
    }
    const state = session.state;
    if (!state.regions[region.id]) {
        return;
    }
    const payload = buildRegionPayload(region);
    setSaveStatus("自动保存：正在更新标本框…", "saving");
    try {
        const result = await dispatchAnnotationEvent({
            aggregateType: "region",
            aggregateId: region.id,
            operation: "update",
            payload
        }, session);
        state.regions[region.id] = {
            ...state.regions[region.id],
            ...payload,
            id: region.id
        };
        if (isCurrentDocumentSession(session)) {
            renderAnnotationState();
            if (hasBlockingSyncDiagnostic(session.document.documentId, result?.diagnostic)) {
                setSaveStatus("自动保存：标本框修改已保留；同批同步仍需核对", "error");
            } else if (!canClaimAnnotationSaved(session.document.documentId)) {
                setSaveStatus("自动保存：标本框修改已保存在本地待同步", "offline");
            } else {
                setSaveStatus(`自动保存：已保存（revision ${state.revision}）`, "saved");
            }
        }
    } catch (error) {
        console.error("Region resize failed", error);
        updateSessionRevisionFromError(session, error);
        if (isCurrentDocumentSession(session)) {
            renderAnnotationState();
            setSaveStatus("自动保存：标本框更新失败", "error");
            showToast(`标本框更新失败：${error.message}`, "error");
        }
    }
}

async function handleRegionCreated(region) {
    const session = captureDocumentSession();
    if (!session) {
        return;
    }
    if (!session.ready) {
        annotationCanvas.renderRegions(Object.values(session.state.regions));
        showToast("标注状态尚未加载，本次框选未保存。", "error");
        return;
    }
    if (renderFallback) {
        return;
    }
    if (currentTool === "chart") {
        openEvidencePopover("chart", region);
        return;
    }
    if (currentTool === "text") {
        if (selectedSpecimenId && session.state.specimen_cards[selectedSpecimenId]) {
            openEvidencePopover("text", manualTextSelectionFromRegion(region));
        } else {
            annotationCanvas.renderRegions(Object.values(session.state.regions));
            showToast("请先使用“框选”创建标本卡，再手动录入文本证据。", "error");
        }
        return;
    }

    const duplicate = findDuplicateSpecimen(session, region);
    if (duplicate) {
        const [cardId] = duplicate;
        const existingRegion = session.state.regions[session.state.specimen_cards[cardId].region_id];
        const action = await chooseDuplicateSpecimenAction(cardId, existingRegion.normalized_bbox);
        if (!isCurrentDocumentSession(session)) {
            return;
        }
        if (action === "merge") {
            if (selectMergedSpecimen(session, cardId)) {
                setViewerStatus(`已合并到已有标本 · ${specimenLabel(cardId)}`);
                showToast("已合并到已有标本，未创建新区域或标本卡。", "success");
            } else {
                annotationCanvas.renderRegions(Object.values(session.state.regions));
                showToast("已有标本已失效，本次框选未保存。", "error");
            }
            return;
        }
        if (action !== "keep") {
            annotationCanvas.renderRegions(Object.values(session.state.regions));
            return;
        }
    }

    const shouldOfferManualText = !currentPageHasText && viewer?.ocrStatus !== "ready";
    const documentId = session.document.documentId;
    const state = session.state;
    const pageId = pageIdFor(region.pageNo);
    const regionId = createId("r");
    const specimenId = createId("s");
    const regionPayload = buildRegionPayload(region);
    let createdSpecimenId = null;

    setSaveStatus("自动保存：正在保存区域…", "saving");
    try {
        await runExclusive(async () => {
            await sendAnnotationEvent(session, {
                aggregateType: "region",
                aggregateId: regionId,
                operation: "create",
                payload: regionPayload
            });
            if (!isSameDocumentState(session, state)) {
                throw new Error("文档会话状态已改变，区域批次已停止。");
            }
            state.regions[regionId] = { id: regionId, ...regionPayload };
            if (isCurrentDocumentSession(session)) {
                annotationCanvas.renderRegions(Object.values(state.regions));
                setSaveStatus("自动保存：正在创建标本卡…", "saving");
            }

            const cardPayload = {
                document_id: documentId,
                page_id: pageId,
                region_id: regionId,
                scale_unit: "μm",
                image_verified: false
            };
            try {
                await sendAnnotationEvent(session, {
                    aggregateType: "specimen_card",
                    aggregateId: specimenId,
                    operation: "create",
                    payload: cardPayload
                }, { maxAttempts: SPECIMEN_CARD_CREATE_MAX_ATTEMPTS });
            } catch (cardError) {
                updateSessionRevisionFromError(session, cardError);
                const compensationState = session.state;
                try {
                    await sendAnnotationEvent(session, {
                        aggregateType: "region",
                        aggregateId: regionId,
                        operation: "delete",
                        payload: {}
                    });
                    if (!isSameDocumentState(session, compensationState)) {
                        throw new Error("文档会话状态已改变，补偿响应未写回。");
                    }
                    delete compensationState.regions[regionId];
                } catch (compensationError) {
                    updateSessionRevisionFromError(session, compensationError);
                    const diagnostic = new Error(
                        `标本卡创建失败：${cardError.message}；区域补偿删除失败：${compensationError.message}`
                        + `（document_id=${documentId}, region_id=${regionId}, specimen_id=${specimenId}）。服务端可能仍保留孤立区域。`
                    );
                    diagnostic.name = "AnnotationCompensationError";
                    diagnostic.cause = cardError;
                    diagnostic.compensationError = compensationError;
                    diagnostic.documentId = documentId;
                    diagnostic.regionId = regionId;
                    diagnostic.specimenId = specimenId;
                    throw diagnostic;
                }
                const failure = new Error(`标本卡创建失败：${cardError.message}；已补偿删除区域 ${regionId}。`);
                failure.cause = cardError;
                failure.compensated = true;
                throw failure;
            }
            if (!isSameDocumentState(session, state)) {
                throw new Error("文档会话状态已改变，标本卡批次已停止。");
            }
            state.specimen_cards[specimenId] = { id: specimenId, ...cardPayload };
            createdSpecimenId = specimenId;
            if (isCurrentDocumentSession(session)) {
                selectedSpecimenId = specimenId;
                renderAnnotationState();
                selectTool("select");
                if (hasBlockingSyncDiagnostic(session.document.documentId)) {
                    setSaveStatus("自动保存：标本卡已保留；同批同步仍需核对", "error");
                } else if (!canClaimAnnotationSaved(session.document.documentId)) {
                    setSaveStatus("自动保存：标本卡已保存在本地待同步", "offline");
                } else {
                    setSaveStatus(`自动保存：已保存（revision ${state.revision}）`, "saved");
                    showToast("标本卡已创建。", "success");
                }
            }
        });
        if (shouldOfferManualText && createdSpecimenId && isCurrentDocumentSession(session)) {
            openEvidencePopover("text", manualTextSelectionFromRegion(region), createdSpecimenId);
        }
    } catch (error) {
        console.error("Annotation creation failed", error);
        if (isCurrentDocumentSession(session)) {
            renderAnnotationState();
            setSaveStatus("自动保存：保存失败", "error");
            showToast(`保存失败：${error.message}`, "error");
        }
    }
}

async function handleSpecimenUpdate(cardId, changes, { guard } = {}) {
    const session = captureDocumentSession();
    if (!session || !session.ready) {
        showToast("标注状态尚未加载，修改未保存。", "error");
        renderSelectedSpecimen();
        return { ok: false, code: "not_ready" };
    }
    const state = session.state;
    const previous = state.specimen_cards[cardId];
    if (!previous) return { ok: false, code: "missing_card" };
    setSaveStatus("自动保存：正在保存标本卡…", "saving");
    try {
        const result = await dispatchAnnotationEvent({
            aggregateType: "specimen_card",
            aggregateId: cardId,
            operation: "update",
            payload: changes,
            guard
        }, session);
        if (result?.code === "blocked") return result;
        state.specimen_cards[cardId] = { ...state.specimen_cards[cardId], ...changes, id: cardId };
        const blockingDiagnostic = hasBlockingSyncDiagnostic(session.document.documentId, result?.diagnostic);
        if (isCurrentDocumentSession(session)) {
            renderAnnotationState();
            if (blockingDiagnostic) {
                setSaveStatus("自动保存：标本修改已确认；同批同步仍需核对", "error");
            } else if (result?.queued === true || !canClaimAnnotationSaved(session.document.documentId)) {
                setSaveStatus("自动保存：修改已保存在本地待同步", "offline");
            } else {
                setSaveStatus(`自动保存：已保存（revision ${state.revision}）`, "saved");
            }
        }
        return blockingDiagnostic ? { ...result, diagnostic: result?.diagnostic || localStore.diagnostics() } : result;
    } catch (error) {
        console.error("Specimen card update failed", error);
        if (isCurrentDocumentSession(session)) {
            renderSelectedSpecimen();
            const permanent = error?.diagnostic?.permanent === true;
            setSaveStatus(permanent ? "自动保存：事件被拒绝，已回滚本地修改；输入草稿保留" : "自动保存：保存失败", "error");
            showToast(`标本卡保存失败：${error.message}`, "error");
        }
        return { ok: false, queued: true, diagnostic: error?.diagnostic };
    }
}

function handleLocalSyncStatus({ status, diagnostics } = {}) {
    if (!currentDocument || !annotationStateReady) {
        return;
    }
    const diagnosticItems = diagnosticChain(diagnostics);
    for (const item of diagnosticItems) {
        if (item.code === "stale_revision" && item.document_id) {
            markAnnotationStateStale(item.document_id);
        }
    }
    const currentDiagnostic = diagnosticItems.find((item) =>
        !item.document_id || item.document_id === currentDocument.documentId);
    if (currentDiagnostic?.permanent === true) {
        setSaveStatus("自动保存：事件被永久拒绝，正在核对确认状态", "error");
        return;
    }
    if (currentDiagnostic?.code === "stale_revision") {
        setSaveStatus("自动保存：revision 冲突，草稿已保留，请刷新核对", "error");
        return;
    }
    if (currentDiagnostic?.code === "local_cache_unavailable") {
        setSaveStatus("自动保存：本地缓存不可用，请保持网络连接", "error");
        return;
    }
    if (hasUnresolvedRejectedEvents(currentDocument.documentId)) {
        setSaveStatus("自动保存：事件被永久拒绝，正在核对确认状态", "error");
        return;
    }
    const noCurrentDocumentDiagnostic = !currentDiagnostic;
    if (noCurrentDocumentDiagnostic
        && status === "offline"
        && settledAnnotationDocuments.has(currentDocument.documentId)) {
        return;
    }
    const otherDocumentStatusOnly = status === "error"
        && !hasDocumentSyncDiagnostic(currentDocument.documentId, diagnostics);
    if (noCurrentDocumentDiagnostic
        && (status === "saved" || status === "saving" || otherDocumentStatusOnly)) {
        scheduleAnnotationStateReconcile();
        return;
    }
    if (status === "offline") {
        setSaveStatus("自动保存：离线，修改已保存到本地待同步", "offline");
        return;
    }
    setSaveStatus("自动保存：同步失败，请检查网络后重试", "error");
}

async function handleAnnotationFlushError(error, synced = []) {
    const session = captureDocumentSession();
    if (!session?.ready) return;
    const diagnostic = error?.diagnostic || {};
    const documentId = session.document.documentId;
    if ((!diagnostic.document_id || diagnostic.document_id === documentId)
        && diagnostic.code === "stale_revision") {
        discardBackfillDraftSnapshotsForDiagnostic(documentId, diagnostic);
    }
    markSyncedEventRecords(synced);
    markRejectedEventRecords(diagnostic);
    if (diagnostic.document_id && diagnostic.document_id !== documentId) {
        if (diagnostic.code === "stale_revision") markAnnotationStateStale(diagnostic.document_id);
        const currentRejected = rejectedEventsForDocument(diagnostic, documentId);
        const currentSynced = (Array.isArray(synced) ? synced : [])
            .filter((item) => item.document_id === documentId);
        if (currentRejected.length > 0) {
            const currentServerRevision = serverRevisionForDiagnostic(diagnostic, documentId);
            const currentDiagnosticSource = diagnosticChain(diagnostic).find((item) =>
                rejectedEventInfos(item).some((event) => event.document_id === documentId)) || diagnostic;
            await handleAnnotationFlushError({
                diagnostic: {
                    ...currentDiagnosticSource,
                    ...currentRejected[0],
                    document_id: documentId,
                    server_revision: currentServerRevision,
                    rejected_events: currentRejected,
                    previous_diagnostic: null,
                    secondary_diagnostic: null,
                    allow_authoritative_refresh: true
                }
            }, currentSynced);
        } else if (currentSynced.length > 0) {
            await confirmCurrentStateAfterFlush(currentSynced);
            if (isCurrentDocumentSession(session) && canClaimAnnotationSaved(documentId)) {
                setSaveStatus(`自动保存：已保存（revision ${session.state.revision}）`, "saved");
            }
        }
        return;
    }
    const mutationSequenceAtError = annotationMutationSequence;
    let prefetchedConfirmed = null;
    let confirmedFetchFailed = false;
    if (diagnostic.permanent === true && !localStore.readCachedState(documentId)) {
        try {
            prefetchedConfirmed = await fetchServerAnnotationState(documentId);
        } catch {
            confirmedFetchFailed = true;
        }
    }
    await runExclusive(async () => {
        if (!isCurrentDocumentSession(session)) return;
        let draftCleanupFailed = false;
        for (const item of Array.isArray(synced) ? synced : []) {
            if (item.document_id === documentId && Number.isInteger(item.revision)) {
                session.state.revision = Math.max(session.state.revision, item.revision);
            }
        }
        if (diagnostic.permanent === true) {
            rejectionStatusDocuments.add(documentId);
            settledAnnotationDocuments.delete(documentId);
            const draftBlockFailed = await blockInputDraftsForDiagnostic(documentId, diagnostic);
            const recovered = await recoverRejectedEventState(session, diagnostic, synced);
            let message;
            if (recovered) {
                if (recovered.cacheable) {
                    localStore.cacheState(recovered.confirmedState);
                    try {
                        await clearInputDraftsForSyncedEvents(documentId, synced);
                    } catch (cleanupError) {
                        draftCleanupFailed = true;
                        console.error("Synced input draft cleanup failed during rejection recovery", cleanupError);
                    }
                    cleanupConfirmedEventRecords(documentId);
                }
                restoreAnnotationStateInPlace(session.state, recovered.uiState);
                if (recovered.requiresRefresh) markAnnotationStateStale(documentId);
                if (recovered.hasPending && !recovered.requiresRefresh) scheduleAnnotationFlushRetry();
                localStore.acknowledgeDiagnostics(documentId);
                message = recovered.requiresRefresh
                    ? "自动保存：事件被永久拒绝，已恢复确认快照；仍有待核对修改，请刷新核对"
                    : recovered.hasPending
                        ? "自动保存：事件被永久拒绝，已恢复确认快照；待同步修改将重试"
                        : recovered.serverRevisionAhead
                            ? "自动保存：事件被永久拒绝，已恢复确认快照；服务端 revision 已校准"
                            : "自动保存：事件被永久拒绝，已恢复确认快照；被拒事件未写入缓存";
            } else {
                const hasNewerLocalChanges = annotationMutationSequence > mutationSequenceAtError;
                let confirmed = prefetchedConfirmed;
                let confirmedFromCache = false;
                if (!confirmed) {
                    if (!confirmedFetchFailed) {
                        try {
                            confirmed = await fetchServerAnnotationState(documentId);
                        } catch {
                            confirmedFromCache = true;
                        }
                    } else {
                        confirmedFromCache = true;
                    }
                    if (!confirmed) confirmed = localStore.readCachedState(documentId);
                }
                if (hasNewerLocalChanges) {
                    markAnnotationStateStale(documentId);
                    message = "自动保存：事件被永久拒绝，已保留更新后的本地修改；请刷新核对";
                } else if (!confirmed) {
                    markAnnotationStateStale(documentId);
                    message = "自动保存：事件被永久拒绝，无可用确认快照；未缓存乐观状态，请刷新核对";
                } else {
                    const syncedItems = (Array.isArray(synced) ? synced : [])
                        .filter((item) => item.document_id === documentId && Number.isInteger(item.revision));
                    const syncedRevisions = syncedItems.map((item) => item.revision);
                    const latestSyncedRevision = Math.max(0, ...syncedRevisions);
                    const shouldReplaySynced = confirmed.revision < latestSyncedRevision;
                    const syncedIds = new Set(syncedItems.map((item) => item.event_id));
                    const syncedRecords = [...annotationEventRecords.values()]
                        .filter((record) => record.event.document_id === documentId && syncedIds.has(record.event.event_id))
                        .sort((left, right) => left.sequence - right.sequence);
                    const hasUnreplayableSynced = shouldReplaySynced && syncedIds.size > syncedRecords.length;
                    const diagnosticServerRevision = serverRevisionForDiagnostic(diagnostic, documentId);
                    const serverRevision = Number.isInteger(diagnosticServerRevision)
                        ? diagnosticServerRevision
                        : confirmed.revision;
                    const latestRevision = Math.max(confirmed.revision, ...syncedRevisions);
                    const revisionFloor = annotationRevisionFloors.get(documentId) || 0;
                    const serverRevisionAhead = serverRevision > latestRevision;
                    markRejectedEventRecordsRecovered(documentId);
                    if (hasUnreplayableSynced) {
                        markAnnotationStateStale(documentId);
                        localStore.acknowledgeDiagnostics(documentId);
                        message = "自动保存：事件被永久拒绝，已确认事件无法完整恢复，请刷新核对";
                    } else {
                        restoreAnnotationStateInPlace(session.state, confirmed);
                        if (shouldReplaySynced) {
                            for (const record of syncedRecords) {
                                replayAnnotationEvents(session.state, [record.event]);
                            }
                        }
                        const confirmedSnapshot = cloneAnnotationValue(session.state);
                        confirmedSnapshot.revision = latestRevision;
                        localStore.cacheState(confirmedSnapshot);
                        try {
                            await clearInputDraftsForSyncedEvents(documentId, syncedItems);
                        } catch (cleanupError) {
                            draftCleanupFailed = true;
                            console.error("Synced input draft cleanup failed during rejection recovery", cleanupError);
                        }
                        clearAnnotationRevisionFloorIfConfirmed(documentId, latestRevision);
                        session.state.revision = Math.max(latestRevision, revisionFloor);
                        const confirmedSnapshotBehindServer = confirmedFromCache
                            && serverRevisionAhead
                            && revisionFloor < serverRevision;
                        if (confirmedSnapshotBehindServer) markAnnotationStateStale(documentId);
                        try {
                            const pending = await localStore.pending(documentId);
                            if (pending.length > 0) {
                                replayAnnotationEvents(session.state, pending);
                            } else {
                                cleanupConfirmedEventRecords(documentId);
                            }
                        } catch (pendingError) {
                            console.error("Pending annotation read after rejection failed", pendingError);
                        }
                        localStore.acknowledgeDiagnostics(documentId);
                        message = confirmedSnapshotBehindServer
                            ? "自动保存：事件被永久拒绝，已恢复确认快照；快照 revision 落后，请刷新核对"
                            : serverRevisionAhead && revisionFloor >= serverRevision
                                ? "自动保存：事件被永久拒绝，已恢复确认快照；服务端 revision 已校准"
                                : "自动保存：事件被永久拒绝，已恢复最后确认状态；输入草稿保留";
                    }
                }
            }
            if (isCurrentDocumentSession(session)) {
                renderAnnotationState();
                setSaveStatus(
                    draftBlockFailed
                        ? "自动保存：输入草稿保存失败，请保持页面打开"
                        : draftCleanupFailed
                            ? "自动保存：已恢复确认状态；输入草稿清理失败，请保持页面打开"
                            : message,
                    "error"
                );
            }
            return;
        }
        if (diagnostic.code === "stale_revision") {
            markAnnotationStateStale(documentId);
            if (Number.isInteger(diagnostic.server_revision)) {
                session.state.revision = Math.max(session.state.revision, diagnostic.server_revision);
            }
            setSaveStatus("自动保存：revision 冲突，草稿已保留，请刷新核对", "error");
            return;
        }
        if (diagnostic.status === "offline" || diagnostic.code === "network_error") {
            setSaveStatus("自动保存：离线，修改已保存到本地待同步", "offline");
        }
    });
}

async function reconcileAnnotationStateAfterSync() {
    if (annotationInteractionActive()) {
        scheduleAnnotationStateReconcile(200);
        return;
    }
    const session = captureDocumentSession();
    const diagnostic = localStore?.diagnostics();
    if (!session?.ready
        || rejectionStatusDocuments.has(session.document.documentId)
        || geoContextBusy
        || inputDraftsForDocument(session.document.documentId).size > 0
        || hasUnresolvedRejectedEvents(session.document.documentId)
        || isAnnotationStateStale(session.document.documentId)
        || hasBlockingSyncDiagnostic(session.document.documentId, diagnostic)) {
        return;
    }
    await runExclusive(async () => {
        if (!isCurrentDocumentSession(session)) return;
        if (annotationInteractionActive()) {
            scheduleAnnotationStateReconcile(200);
            return;
        }
        if (geoContextBusy
            || inputDraftsForDocument(session.document.documentId).size > 0
            || hasUnresolvedRejectedEvents(session.document.documentId)
            || isAnnotationStateStale(session.document.documentId)
            || hasBlockingSyncDiagnostic(session.document.documentId, localStore?.diagnostics())) {
            return;
        }
        try {
            const pending = await localStore.pending(session.document.documentId);
            if (!isCurrentDocumentSession(session)) return;
            if (annotationInteractionActive()) {
                scheduleAnnotationStateReconcile(200);
                return;
            }
            if (pending.length > 0) return;
            const mutationSequence = annotationMutationSequence;
            const state = await fetchServerAnnotationState(session.document.documentId);
            if (!isCurrentDocumentSession(session)) return;
            if (annotationInteractionActive()) {
                scheduleAnnotationStateReconcile(200);
                return;
            }
            if (annotationMutationSequence !== mutationSequence
                || hasBlockingSyncDiagnostic(session.document.documentId, localStore?.diagnostics())) {
                return;
            }
            const pendingAfterFetch = await localStore.pending(session.document.documentId);
            if (!isCurrentDocumentSession(session)) return;
            if (annotationInteractionActive()) {
                scheduleAnnotationStateReconcile(200);
                return;
            }
            if (pendingAfterFetch.length > 0
                || geoContextBusy
                || inputDraftsForDocument(session.document.documentId).size > 0
                || state.revision < session.state.revision) {
                return;
            }
            await pruneConfirmedInputDrafts(session.document.documentId, state);
            if (!isCurrentDocumentSession(session)) return;
            if (annotationInteractionActive()) {
                scheduleAnnotationStateReconcile(200);
                return;
            }
            if (hasBlockingSyncDiagnostic(session.document.documentId, localStore?.diagnostics())) return;
            settledAnnotationDocuments.add(session.document.documentId);
            localStore.cacheState(state);
            applyLoadedAnnotationState(session, state, session.state);
            setSaveStatus(`自动保存：已保存并同步（revision ${state.revision}）`, "saved");
            await scheduleRestoredInputDrafts(session.document.documentId);
        } catch (error) {
            console.error("Annotation state reconciliation failed", error);
        }
    });
}

async function confirmCurrentStateAfterFlush(synced = []) {
    const session = captureDocumentSession();
    if (!session?.ready) {
        return;
    }
    await runExclusive(async () => {
        if (!isCurrentDocumentSession(session)) {
            return;
        }
        markSyncedEventRecords(synced);
        for (const item of Array.isArray(synced) ? synced : []) {
            if (item.document_id === session.document.documentId && Number.isInteger(item.revision)) {
                session.state.revision = Math.max(session.state.revision, item.revision);
            }
        }
        try {
            const remaining = await localStore.pending(session.document.documentId);
            const diagnostic = localStore.diagnostics();
            const diagnosticBlocksConfirmation = diagnostic?.permanent === true
                && (!diagnostic.document_id || diagnostic.document_id === session.document.documentId);
            if (remaining.length === 0
                && !diagnosticBlocksConfirmation
                && !hasUnresolvedRejectedEvents(session.document.documentId)
                && !isAnnotationStateStale(session.document.documentId)
                && isCurrentDocumentSession(session)) {
                settledAnnotationDocuments.add(session.document.documentId);
                await localStore.confirmCachedState(session.state);
                await clearInputDraftsForSyncedEvents(session.document.documentId, synced);
                clearAnnotationRevisionFloorIfConfirmed(session.document.documentId, session.state.revision);
                cleanupConfirmedEventRecords(session.document.documentId);
                await pruneConfirmedInputDrafts(session.document.documentId, session.state);
                await scheduleRestoredInputDrafts(session.document.documentId);
            }
        } catch (error) {
            console.error("Local annotation confirmation failed", error);
        }
    });
}

function initialiseAnnotationStores() {
    localStore = new LocalAnnotationStore({
        onStatus: handleLocalSyncStatus,
        onFlushed: (synced) => { void confirmCurrentStateAfterFlush(synced); },
        onFlushError: (error, synced) => { void handleAnnotationFlushError(error, synced); }
    });
    exportPanel = new ExportPanel();
}

function bindEvents() {
    elements.form.addEventListener("submit", importDocument);
    elements.zipForm.addEventListener("submit", importAnnotatedDocument);
    elements.reloadStaleButton?.addEventListener("click", () => void reloadStaleDocument());
    elements.previousPage.addEventListener("click", () => void renderPage(currentPage - 1));
    elements.nextPage.addEventListener("click", () => void renderPage(currentPage + 1));
    elements.pageInput.addEventListener("change", () => void renderPage(Number(elements.pageInput.value)));
    elements.zoomOut.addEventListener("click", () => void renderScale(viewer.scale - 0.15));
    elements.zoomIn.addEventListener("click", () => void renderScale(viewer.scale + 0.15));
    elements.fitWidth.addEventListener("click", () => void renderFitWidth());

    for (const button of elements.toolButtons) {
        button.addEventListener("click", () => selectTool(button.dataset.tool));
    }
    for (const button of elements.evidenceButtons) {
        button.addEventListener("click", () => selectEvidenceView(button.dataset.evidenceView));
    }

    viewer.on("render-started", handleRenderStarted);
    viewer.on("render-finished", handleRenderFinished);
    viewer.on("page-rendered", ({ width, height }) => {
        elements.pdfPage.style.width = `${width}px`;
        elements.pdfPage.style.height = `${height}px`;
    });
    viewer.on("text-layer-ready", ({ hasText, ocrStatus }) => {
        currentPageHasText = hasText;
        if (ocrStatus && viewer.ocrStatus !== ocrStatus) {
            viewer.ocrStatus = ocrStatus;
        }
        if (!isRendering) {
            setViewerStatus(currentPageStatusMessage());
        }
    });
    viewer.onTextSelection(handleTextSelection);
    annotationCanvas.onRegion(handleRegionCreated);
    specimenCard.bindEvents({
        onInputDraft: handleInputDraft,
        onUpdate: handleSpecimenInputChange,
        onGeoContextUpdate: handleGeoContextInputChange
    });
    elements.copySpecimenButton?.addEventListener("click", openCopySpecimenDialog);
    elements.deleteFigureButton?.addEventListener("click", () => void deleteCurrentFigureData());
    elements.exportButton?.addEventListener("click", () => {
        if (!currentDocument || !annotationStateReady) {
            showToast("请先打开文档并等待标注状态加载。", "error");
            return;
        }
        exportPanel.open(currentDocument.documentId, { beforeExport: ensureAnnotationExportReady });
    });
}

async function boot() {
    try {
        populateStageOptions();
        viewer = new PDFViewer(elements.canvasHost, elements.overlay);
        annotationCanvas = new AnnotationCanvas(viewer, { onRegionResize: handleRegionResize });
        specimenCard = new SpecimenCard();
        evidencePopover = new EvidencePopover();
        evidencePopover.onSave(handleEvidenceSave);
        tableAnnotationPanel = new TableAnnotationPanel(elements.tableAnnotationPanel, {
            getState: () => currentDocument ? {
                documentId: currentDocument.documentId,
                cards: annotationState.specimen_cards,
                evidence: annotationState.evidence,
                ready: annotationStateReady
            } : null,
            fetchTables: fetchTableDefinitions,
            cardLabel: specimenLabel,
            save: saveTableAnnotationPlans,
            preview: previewTableCell
        });
        initialiseAnnotationStores();
        specimenCard.render(null);
        bindEvents();
        updatePageControls();
        setSaveStatus("自动保存：等待导入文档");
        await loadSavedDocument();
    } catch (error) {
        console.error("Annotation viewer initialisation failed", error);
        setViewerStatus("查看器初始化失败");
        showToast(error.message, "error");
    }
}

void boot();
