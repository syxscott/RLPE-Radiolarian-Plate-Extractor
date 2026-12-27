/**
 * 表格批标事件计划：单元格 / 整行的 region → evidence 事件生成、确定性 ID 与自然键去重。
 *
 * 纯 ES module，无外部依赖，可同时在浏览器与 Node 测试中导入。
 * 后端 context：POST /annotations/events/batch 原子应用事件；本模块只生成"create"事件。
 */

const REGION_ID_PREFIX = "r_tbl_";
const EVIDENCE_ID_PREFIX = "e_tbl_";
const HASH_HEX_LENGTH = 16;

// 缺省几何推导用的页面尺寸（A4，单位 PDF point）。调用方应尽量传入真实 pdfBbox/viewportBbox。
const DEFAULT_PDF_PAGE_WIDTH = 595.28;
const DEFAULT_PDF_PAGE_HEIGHT = 841.89;
const DEFAULT_VIEWPORT_WIDTH = DEFAULT_PDF_PAGE_WIDTH;
const DEFAULT_VIEWPORT_HEIGHT = DEFAULT_PDF_PAGE_HEIGHT;

function isRecord(value) {
    return value !== null && typeof value === "object" && !Array.isArray(value);
}

function isFiniteNumber(value) {
    return typeof value === "number" && Number.isFinite(value);
}

function assertNonEmptyString(value, label) {
    if (typeof value !== "string" || value.trim() === "") {
        throw new TypeError(`${label} 必须是非空字符串。`);
    }
    return value;
}

function normalizeColumn(value, label = "column") {
    if (isFiniteNumber(value)) return String(value);
    return assertNonEmptyString(value, label);
}

function normalizeMatchKey(matchKey) {
    if (matchKey === null || matchKey === undefined) return null;
    if (typeof matchKey !== "string" || matchKey.trim() === "") {
        throw new TypeError("matchKey 必须是非空字符串或 null。");
    }
    return matchKey;
}

function normalizeLegend(legend) {
    if (legend === null || legend === undefined) return null;
    if (typeof legend !== "string") {
        throw new TypeError("legend 必须是字符串或 null。");
    }
    return legend.trim() === "" ? null : legend;
}

function isBlankCellValue(value) {
    if (value === null || value === undefined) return true;
    if (typeof value === "string") return value.trim() === "";
    return false;
}

function normalizeCellValue(value) {
    if (isBlankCellValue(value)) {
        throw new TypeError("单元格值为空，不能生成表格事件。");
    }
    if (typeof value === "string") return value;
    if (isFiniteNumber(value)) return value;
    throw new TypeError("单元格值必须是字符串或有限数字。");
}

function assertBboxShape(value, label) {
    if (!Array.isArray(value) || value.length !== 4 || !value.every(isFiniteNumber)) {
        throw new RangeError(`${label} 必须是由 4 个有限数组成的数组。`);
    }
    if (value[0] > value[2] || value[1] > value[3]) {
        throw new RangeError(`${label} 必须按 [x0, y0, x1, y1] 有序排列。`);
    }
    return [...value];
}

function assertNormalizedBbox(value, label = "bbox") {
    const bbox = assertBboxShape(value, label);
    if (bbox.some((item) => item < 0 || item > 1)) {
        throw new RangeError(`${label} 必须位于 0–1 范围内。`);
    }
    return bbox;
}

function assertPdfBbox(value, label = "pdfBbox") {
    const bbox = assertBboxShape(value, label);
    if (bbox.some((item) => item < 0)) {
        throw new RangeError(`${label} 必须由非负有限数组成。`);
    }
    return bbox;
}

function assertViewportBbox(value, label = "viewportBbox") {
    return assertBboxShape(value, label);
}

function assertRotation(value) {
    if (typeof value !== "number") {
        throw new TypeError("rotation 必须是有限数字。");
    }
    if (!Number.isFinite(value)) {
        throw new RangeError("rotation 必须是有限数字。");
    }
    return value;
}

function assertRevision(value, label = "baseRevision") {
    if (typeof value !== "number" || !Number.isInteger(value)) {
        throw new TypeError(`${label} 必须是整数。`);
    }
    if (value < 0) {
        throw new RangeError(`${label} 必须是非负整数。`);
    }
    return value;
}

function assertPageNo(value) {
    if (typeof value !== "number" || !Number.isInteger(value)) {
        throw new TypeError("pageNo 必须是整数。");
    }
    if (value < 1) {
        throw new RangeError("pageNo 必须是从 1 开始的 PDF 页码。");
    }
    return value;
}

function normalizeTimestamp(timestamp) {
    if (timestamp === undefined || timestamp === null) {
        return new Date().toISOString();
    }
    if (typeof timestamp !== "string" || timestamp.trim() === "") {
        throw new TypeError("timestamp 必须是非空 ISO 时间字符串。");
    }
    return timestamp;
}

function normalizePlanContext(input) {
    if (!isRecord(input)) {
        throw new TypeError("事件计划参数必须是对象。");
    }
    return {
        documentId: assertNonEmptyString(input.documentId, "documentId"),
        baseRevision: assertRevision(input.baseRevision, "baseRevision"),
        specimenId: assertNonEmptyString(input.specimenId, "specimenId"),
        table: assertNonEmptyString(input.table, "table"),
        row: assertNonEmptyString(input.row, "row"),
        matchKey: normalizeMatchKey(input.matchKey),
        pageNo: assertPageNo(input.pageNo),
        legend: normalizeLegend(input.legend),
        timestamp: normalizeTimestamp(input.timestamp)
    };
}

function defaultPdfBbox(normalizedBbox) {
    const [x0, y0, x1, y1] = normalizedBbox;
    return [
        x0 * DEFAULT_PDF_PAGE_WIDTH,
        (1 - y1) * DEFAULT_PDF_PAGE_HEIGHT,
        x1 * DEFAULT_PDF_PAGE_WIDTH,
        (1 - y0) * DEFAULT_PDF_PAGE_HEIGHT
    ];
}

function defaultViewportBbox(normalizedBbox) {
    const [x0, y0, x1, y1] = normalizedBbox;
    return [
        x0 * DEFAULT_VIEWPORT_WIDTH,
        y0 * DEFAULT_VIEWPORT_HEIGHT,
        x1 * DEFAULT_VIEWPORT_WIDTH,
        y1 * DEFAULT_VIEWPORT_HEIGHT
    ];
}

async function sha256Hex(text) {
    const subtle = globalThis.crypto?.subtle;
    if (!subtle || typeof subtle.digest !== "function") {
        throw new Error("当前环境不支持 crypto.subtle，无法生成确定性表格 ID。");
    }
    const digest = await subtle.digest("SHA-256", new TextEncoder().encode(text));
    let hex = "";
    for (const byte of new Uint8Array(digest)) {
        hex += byte.toString(16).padStart(2, "0");
    }
    return hex;
}

/**
 * 表格证据自然键：specimen_id + table + row + column（设计 §6.3）。
 * 以 JSON 数组编码，字段边界无歧义；column 的数字与字符串形式归一为同一键。
 */
export function tableCellKey(input = {}) {
    if (!isRecord(input)) {
        throw new TypeError("tableCellKey 需要对象参数。");
    }
    const specimenId = assertNonEmptyString(input.specimenId, "specimenId");
    const table = assertNonEmptyString(input.table, "table");
    const row = assertNonEmptyString(input.row, "row");
    const column = normalizeColumn(input.column, "column");
    return JSON.stringify([specimenId, table, row, column]);
}

/**
 * 由自然键计算确定性聚合 ID：SHA-256 十六进制前 16 位，前缀 r_tbl_ / e_tbl_。
 */
export async function deterministicTableIds(key) {
    if (typeof key !== "string" || key.trim() === "") {
        throw new TypeError("自然键必须是非空字符串。");
    }
    const hashPrefix = (await sha256Hex(key)).slice(0, HASH_HEX_LENGTH);
    return {
        regionId: `${REGION_ID_PREFIX}${hashPrefix}`,
        evidenceId: `${EVIDENCE_ID_PREFIX}${hashPrefix}`
    };
}

/**
 * 单个单元格事件计划：先 region（base_revision = baseRevision）后 evidence（+1）。
 *
 * 可选输入：pdfBbox / viewportBbox / rotation（缺省时由 normalized bbox 推导出一致的占位几何），
 * timestamp（缺省为当前 ISO 时间）。空白单元格（null/undefined/空串/纯空白）会被拒绝。
 */
export async function buildCellEventPlan(input = {}) {
    const context = normalizePlanContext(input);
    const column = normalizeColumn(input.column, "column");
    const value = normalizeCellValue(input.value);
    const normalizedBbox = assertNormalizedBbox(input.bbox, "bbox");
    const pdfBbox = input.pdfBbox === undefined || input.pdfBbox === null
        ? defaultPdfBbox(normalizedBbox)
        : assertPdfBbox(input.pdfBbox, "pdfBbox");
    const viewportBbox = input.viewportBbox === undefined || input.viewportBbox === null
        ? defaultViewportBbox(normalizedBbox)
        : assertViewportBbox(input.viewportBbox, "viewportBbox");
    const rotation = input.rotation === undefined || input.rotation === null
        ? 0
        : assertRotation(input.rotation);

    const key = tableCellKey({
        specimenId: context.specimenId,
        table: context.table,
        row: context.row,
        column
    });
    const { regionId, evidenceId } = await deterministicTableIds(key);

    const [x0, y0, x1, y1] = normalizedBbox;
    const pageId = `p${context.pageNo}`;
    const regionPayload = {
        page_id: pageId,
        geometry_type: "rectangle",
        geometry_json: {
            type: "rectangle",
            x: x0,
            y: y0,
            width: x1 - x0,
            height: y1 - y0,
            viewport_bbox: [...viewportBbox],
            rotation
        },
        normalized_bbox: normalizedBbox,
        pdf_bbox: pdfBbox,
        viewport_bbox: [...viewportBbox],
        rotation
    };
    const evidencePayload = {
        specimen_id: context.specimenId,
        source_kind: "chart",
        chart_type: "table",
        data_type: "table_cell",
        value_json: {
            table: context.table,
            row: context.row,
            match_key: context.matchKey,
            column,
            value,
            page_no: context.pageNo,
            legend: context.legend
        },
        source_note: `${context.table}, PDF page ${context.pageNo}, row ${context.row}, column ${column}`,
        region_id: regionId
    };

    return {
        events: [
            {
                event_id: regionId,
                document_id: context.documentId,
                aggregate_type: "region",
                aggregate_id: regionId,
                operation: "create",
                payload: regionPayload,
                base_revision: context.baseRevision,
                timestamp: context.timestamp
            },
            {
                event_id: evidenceId,
                document_id: context.documentId,
                aggregate_type: "evidence",
                aggregate_id: evidenceId,
                operation: "create",
                payload: evidencePayload,
                base_revision: context.baseRevision + 1,
                timestamp: context.timestamp
            }
        ],
        key
    };
}

function resolveRowColumn(element, index) {
    if (typeof element === "string" || isFiniteNumber(element)) {
        return {
            column: normalizeColumn(element, `columns[${index}]`),
            value: undefined,
            element: null
        };
    }
    if (!isRecord(element)) {
        throw new TypeError(`columns[${index}] 必须是列标识（字符串/数字）或列对象。`);
    }
    let keyCandidate;
    for (const candidate of [element.key, element.column, element.id, element.label]) {
        if (candidate === undefined || candidate === null) continue;
        if (typeof candidate === "string" && candidate.trim() === "") continue;
        if (typeof candidate === "string" || isFiniteNumber(candidate)) {
            keyCandidate = candidate;
            break;
        }
        throw new TypeError(`columns[${index}] 的列标识必须是字符串或有限数字。`);
    }
    if (keyCandidate === undefined) {
        throw new TypeError(`columns[${index}] 缺少列标识（key/label）。`);
    }
    return {
        column: normalizeColumn(keyCandidate, `columns[${index}].key`),
        value: element.value,
        element
    };
}

/**
 * 从 bboxes 条目（数组或对象）与列对象自身的几何字段解析单元格几何。
 * 优先级：bboxes 条目 > 列对象字段；未提供的 pdfBbox/viewportBbox/rotation 留给单元格计划推导默认值。
 */
function resolveColumnGeometry(bboxEntry, columnElement, column) {
    const entries = [];
    if (bboxEntry !== undefined && bboxEntry !== null) entries.push(bboxEntry);
    if (isRecord(columnElement)) entries.push(columnElement);
    if (entries.length === 0) {
        throw new Error(`缺少列 ${column} 的 bbox。`);
    }

    let bbox;
    let pdfBbox;
    let viewportBbox;
    let rotation;
    for (const entry of entries) {
        if (Array.isArray(entry)) {
            if (bbox === undefined) bbox = entry;
            continue;
        }
        if (!isRecord(entry)) {
            throw new TypeError(`列 ${column} 的 bbox 必须是数组或几何对象。`);
        }
        if (bbox === undefined) {
            bbox = entry.bbox ?? entry.normalizedBbox ?? entry.normalized_bbox;
        }
        if (pdfBbox === undefined) pdfBbox = entry.pdfBbox;
        if (viewportBbox === undefined) viewportBbox = entry.viewportBbox;
        if (rotation === undefined) rotation = entry.rotation;
    }
    if (bbox === undefined) {
        throw new Error(`缺少列 ${column} 的 normalized bbox。`);
    }
    return { bbox, pdfBbox, viewportBbox, rotation };
}

/**
 * 整行事件计划：按 columns 顺序只为非空列生成 region/evidence 对，base_revision 连续递增。
 *
 * columns 元素：列标识字符串/数字（无值 → 跳过），或 { key|column|id|label, label, value, bbox?, ... } 对象。
 * bboxes：数组按 columns 下标对齐，或对象按列 key 索引；条目为 normalized bbox 四元数组，
 * 或 { bbox|normalizedBbox, pdfBbox?, viewportBbox?, rotation? } 几何对象。
 * 返回 { events, keys, plans }；plans 为每列的单元格计划，可直接传给 filterNewPlans。
 */
export async function buildRowEventPlan(input = {}) {
    const context = normalizePlanContext(input);
    if (!Array.isArray(input.columns)) {
        throw new TypeError("columns 必须是列数组。");
    }
    const { bboxes } = input;
    if (bboxes !== undefined && bboxes !== null && !Array.isArray(bboxes) && !isRecord(bboxes)) {
        throw new TypeError("bboxes 必须是数组或按列 key 索引的对象。");
    }

    const events = [];
    const keys = [];
    const plans = [];
    const seenColumns = new Set();

    for (const [index, element] of input.columns.entries()) {
        const { column, value, element: columnElement } = resolveRowColumn(element, index);
        if (isBlankCellValue(value)) continue;
        const cellValue = normalizeCellValue(value);
        if (seenColumns.has(column)) {
            throw new Error(`列 ${column} 在同一行计划中重复。`);
        }
        seenColumns.add(column);

        let bboxEntry;
        if (Array.isArray(bboxes)) {
            bboxEntry = bboxes[index];
        } else if (isRecord(bboxes) && Object.hasOwn(bboxes, column)) {
            bboxEntry = bboxes[column];
        }
        const geometry = resolveColumnGeometry(bboxEntry, columnElement, column);

        const cellPlan = await buildCellEventPlan({
            documentId: context.documentId,
            baseRevision: context.baseRevision + events.length,
            specimenId: context.specimenId,
            table: context.table,
            row: context.row,
            matchKey: context.matchKey,
            column,
            value: cellValue,
            pageNo: context.pageNo,
            bbox: geometry.bbox,
            pdfBbox: geometry.pdfBbox,
            viewportBbox: geometry.viewportBbox,
            rotation: geometry.rotation,
            legend: context.legend,
            timestamp: context.timestamp
        });
        events.push(...cellPlan.events);
        keys.push(cellPlan.key);
        plans.push(cellPlan);
    }

    return { events, keys, plans };
}

function readPlanCell(plan) {
    if (!isRecord(plan)) {
        throw new TypeError("事件计划必须是对象。");
    }
    const key = plan.key;
    if (typeof key !== "string" || key.trim() === "") {
        throw new TypeError("事件计划缺少有效自然键。");
    }
    if (Object.hasOwn(plan, "value")) {
        return { key, value: plan.value };
    }
    if (Array.isArray(plan.events)) {
        const evidenceEvent = plan.events.find((event) => isRecord(event) && event.aggregate_type === "evidence");
        const value = evidenceEvent?.payload?.value_json?.value;
        if (value !== undefined) {
            return { key, value };
        }
    }
    throw new TypeError("事件计划缺少可比较的单元格值。");
}

function indexExistingTableEvidence(existingEvidence) {
    const index = new Map();
    if (existingEvidence === null || existingEvidence === undefined) {
        return index;
    }
    let items;
    if (Array.isArray(existingEvidence)) {
        items = existingEvidence;
    } else if (isRecord(existingEvidence)) {
        items = Object.values(existingEvidence);
    } else {
        throw new TypeError("existingEvidence 必须是证据对象映射或数组。");
    }
    for (const item of items) {
        if (!isRecord(item) || !isRecord(item.value_json)) continue;
        let key;
        try {
            key = tableCellKey({
                specimenId: item.specimen_id,
                table: item.value_json.table,
                row: item.value_json.row,
                column: item.value_json.column
            });
        } catch {
            // 非表格单元格证据（文本、其他图表预设或缺少自然键字段）不参与冲突判定。
            continue;
        }
        const values = index.get(key);
        if (values) values.push(item.value_json.value);
        else index.set(key, [item.value_json.value]);
    }
    return index;
}

/**
 * 按自然键过滤事件计划：
 * - fresh：不存在同键证据（也不存在同键异值候选）的计划，可安全创建；
 * - skipped：同键且值一致的现有证据，或同键同值的重复候选；
 * - conflicts：同键但值不一致（含现有多值分歧或候选自身分歧），不静默覆盖。
 */
export function filterNewPlans(plans, existingEvidence = {}) {
    if (!Array.isArray(plans)) {
        throw new TypeError("plans 必须是事件计划数组。");
    }
    const existingByKey = indexExistingTableEvidence(existingEvidence);
    const order = [];
    const entriesByKey = new Map();
    for (const plan of plans) {
        const { key, value } = readPlanCell(plan);
        const existingEntry = entriesByKey.get(key);
        if (!existingEntry) {
            const entry = { key, plan, value, duplicates: 0, conflictingDuplicate: false };
            entriesByKey.set(key, entry);
            order.push(entry);
            continue;
        }
        if (Object.is(existingEntry.value, value)) {
            existingEntry.duplicates += 1;
        } else {
            existingEntry.conflictingDuplicate = true;
        }
    }

    const fresh = [];
    const skipped = [];
    const conflicts = [];
    for (const entry of order) {
        const existingValues = existingByKey.get(entry.key);
        let outcome;
        if (entry.conflictingDuplicate) {
            outcome = "conflict";
        } else if (existingValues && existingValues.every((value) => Object.is(value, entry.value))) {
            outcome = "skipped";
        } else if (existingValues) {
            outcome = "conflict";
        } else {
            outcome = "fresh";
        }
        if (outcome === "fresh") {
            fresh.push(entry.plan);
        } else if (outcome === "skipped") {
            skipped.push(entry.key);
        } else {
            conflicts.push(entry.key);
        }
        if (outcome !== "conflict") {
            for (let count = 0; count < entry.duplicates; count += 1) {
                skipped.push(entry.key);
            }
        }
    }
    return { fresh, skipped, conflicts };
}

/**
 * 将事件计划从指定 revision 起重新连续编号。
 *
 * 用于 filterNewPlans 移除重复/冲突计划后填补 base_revision 空洞；只复制计划与事件信封，
 * 自然键、事件 ID、payload 与几何均保持原值，且不修改入参。
 */
export function rebaseEventPlans(plans, baseRevision) {
    if (!Array.isArray(plans)) {
        throw new TypeError("plans 必须是事件计划数组。");
    }
    let nextRevision = assertRevision(baseRevision, "baseRevision");
    return plans.map((plan) => {
        if (!isRecord(plan) || !Array.isArray(plan.events)) {
            throw new TypeError("事件计划必须是包含 events 数组的对象。");
        }
        return {
            ...plan,
            events: plan.events.map((event) => {
                if (!isRecord(event)) {
                    throw new TypeError("事件必须是对象。");
                }
                return { ...event, base_revision: nextRevision++ };
            })
        };
    });
}
