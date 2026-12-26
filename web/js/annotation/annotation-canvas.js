function clamp(value, min, max) {
    return Math.min(max, Math.max(min, value));
}

function validBbox(region) {
    const bbox = region?.normalized_bbox || region?.normalizedBbox || region?.bbox_json;
    if (!Array.isArray(bbox) || bbox.length < 4) {
        return null;
    }
    const values = bbox.slice(0, 4).map(Number);
    return values.every(Number.isFinite) ? values : null;
}

export class AnnotationCanvas {
    constructor(viewer, { onRegionResize } = {}) {
        if (!viewer || typeof viewer.on !== "function") {
            throw new TypeError("AnnotationCanvas 需要 PDFViewer 实例。");
        }
        this.viewer = viewer;
        this.regions = [];
        this.regionHandlers = [];
        this.selectedRegionId = null;
        this.transformerActive = false;
        this.transforming = false;
        this.onRegionResize = typeof onRegionResize === "function" ? onRegionResize : null;
        this.viewer.on("region-created", (region) => {
            for (const callback of this.regionHandlers) {
                callback(region);
            }
        });
        this.viewer.on("page-rendered", () => this.renderRegions(this.regions));
    }

    setTool(tool) {
        this.viewer.setTool(tool);
        this.renderRegions(this.regions);
    }

    setSelectedRegionId(regionId) {
        this.selectedRegionId = typeof regionId === "string" && regionId ? regionId : null;
    }

    hasActiveTransformer() {
        return this.transformerActive;
    }

    isTransforming() {
        return this.transforming;
    }

    onRegion(callback) {
        if (typeof callback !== "function") {
            throw new TypeError("onRegion(callback) 需要函数回调。");
        }
        this.regionHandlers.push(callback);
    }

    renderRegions(regions) {
        this.regions = Array.isArray(regions) ? regions : [];
        const viewport = this.viewer.viewport;
        if (!viewport) {
            return;
        }

        const Konva = globalThis.Konva;
        if (!Konva) {
            throw new Error("Konva 未加载，无法绘制标注区域。");
        }

        this.viewer.clearRegions();
        this.transformerActive = false;
        this.transforming = false;
        const pageId = `p${this.viewer.pageNo}`;
        let selectedNode = null;
        let selectedRegion = null;
        for (const region of this.regions) {
            if (region.page_id !== pageId && region.pageNo !== this.viewer.pageNo) {
                continue;
            }
            const bbox = validBbox(region);
            if (!bbox) {
                continue;
            }
            const [rawLeft, rawTop, rawRight, rawBottom] = bbox;
            const left = clamp(Math.min(rawLeft, rawRight), 0, 1) * viewport.width;
            const top = clamp(Math.min(rawTop, rawBottom), 0, 1) * viewport.height;
            const right = clamp(Math.max(rawLeft, rawRight), 0, 1) * viewport.width;
            const bottom = clamp(Math.max(rawTop, rawBottom), 0, 1) * viewport.height;
            if (right - left < 1 || bottom - top < 1) {
                continue;
            }
            const isSelected = Boolean(region.id) && region.id === this.selectedRegionId;
            const rect = new Konva.Rect({
                name: region.id || "annotation-region",
                x: left,
                y: top,
                width: right - left,
                height: bottom - top,
                stroke: "#2563eb",
                strokeWidth: isSelected ? 2 : 1.5,
                fill: "rgba(37, 99, 235, 0.12)",
                listening: isSelected
            });
            this.viewer.layer.add(rect);
            if (isSelected) {
                selectedNode = rect;
                selectedRegion = region;
            }
        }

        if (selectedNode && selectedRegion && this.viewer.tool === "select") {
            this.transformerActive = true;
            const transformer = new Konva.Transformer({
                listening: true,
                rotateEnabled: false,
                keepRatio: false,
                flipEnabled: false,
                anchorSize: 8,
                borderStroke: "#1d4ed8",
                borderStrokeWidth: 1,
                anchorStroke: "#1d4ed8",
                anchorFill: "#ffffff",
                anchorCornerRadius: 2,
                boundBoxFunc: (oldBox, newBox) => {
                    const x = clamp(newBox.x, 0, Math.max(0, viewport.width - 3));
                    const y = clamp(newBox.y, 0, Math.max(0, viewport.height - 3));
                    return {
                        ...newBox,
                        x,
                        y,
                        width: Math.max(3, Math.min(newBox.width, viewport.width - x)),
                        height: Math.max(3, Math.min(newBox.height, viewport.height - y))
                    };
                }
            });
            this.viewer.layer.add(transformer);
            transformer.nodes([selectedNode]);
            transformer.on("transformstart", () => {
                this.transforming = true;
            });
            transformer.on("transformend", () => {
                this.transforming = false;
                const left = selectedNode.x();
                const top = selectedNode.y();
                const width = selectedNode.width();
                const height = selectedNode.height();
                if (width < 3 || height < 3) {
                    return;
                }
                const right = left + width;
                const bottom = top + height;
                const normalizedBbox = [
                    clamp(left / viewport.width, 0, 1),
                    clamp(top / viewport.height, 0, 1),
                    clamp(right / viewport.width, 0, 1),
                    clamp(bottom / viewport.height, 0, 1)
                ];
                const pdfPointA = viewport.convertToPdfPoint(left, top);
                const pdfPointB = viewport.convertToPdfPoint(right, bottom);
                const pdfBbox = [
                    Math.min(pdfPointA[0], pdfPointB[0]),
                    Math.min(pdfPointA[1], pdfPointB[1]),
                    Math.max(pdfPointA[0], pdfPointB[0]),
                    Math.max(pdfPointA[1], pdfPointB[1])
                ];
                this.onRegionResize?.({
                    id: selectedRegion.id,
                    pageNo: this.viewer.pageNo,
                    normalizedBbox,
                    pdfBbox,
                    viewportBbox: [left, top, right, bottom],
                    rotation: viewport.rotation
                });
            });
        }
        this.viewer.overlayContainer.style.pointerEvents = this.transformerActive
            ? "auto"
            : (this.viewer.canDrawOnOverlay() ? "auto" : "none");
        this.viewer.layer.draw();
    }

    clearHighlight() {
        for (const node of this.viewer.layer.getChildren()) {
            if (node.name() === "evidence-highlight") {
                node.destroy();
            }
        }
        this.viewer.layer.draw();
    }

    highlightEvidence({ region = null, anchor = null } = {}) {
        this.clearHighlight();
        const source = region || anchor;
        const bbox = validBbox(source);
        const viewport = this.viewer.viewport;
        if (!bbox || !viewport) {
            return false;
        }
        const [rawLeft, rawTop, rawRight, rawBottom] = bbox;
        const left = clamp(Math.min(rawLeft, rawRight), 0, 1) * viewport.width;
        const top = clamp(Math.min(rawTop, rawBottom), 0, 1) * viewport.height;
        const right = clamp(Math.max(rawLeft, rawRight), 0, 1) * viewport.width;
        const bottom = clamp(Math.max(rawTop, rawBottom), 0, 1) * viewport.height;
        const Konva = globalThis.Konva;
        if (!Konva) {
            return false;
        }
        const highlight = new Konva.Rect({
            name: "evidence-highlight",
            x: left,
            y: top,
            width: Math.max(2, right - left),
            height: Math.max(2, bottom - top),
            stroke: "#f59e0b",
            strokeWidth: 3,
            fill: "rgba(245, 158, 11, 0.18)",
            listening: false
        });
        this.viewer.layer.add(highlight);
        this.viewer.layer.draw();
        return true;
    }
}
