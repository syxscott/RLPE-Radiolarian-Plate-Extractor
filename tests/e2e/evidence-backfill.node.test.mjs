import test from "node:test";
import assert from "node:assert/strict";
import {
    SPECIMEN_EVIDENCE_CARD_FIELDS,
    buildEvidenceBackfillPatch
} from "../../web/js/annotation/evidence-backfill.js";

const CARD_CASES = [
    ["author", "author"],
    ["family", "family"],
    ["genus", "genus"],
    ["species", "species"],
    ["figure_label", "figure_label"],
    ["specimen_number", "specimen_number"],
    ["occurrence", "occurrence"],
    ["locality", "locality"],
    ["lithology", "lithology"],
    ["measurement", "measurement"],
    ["table_cell", "table_cell"],
    ["other", "other"]
];
const GEO_CASES = [
    ["formation", "formation", false],
    ["member", "member", false],
    ["bed", "bed", false],
    ["sample", "sample", false],
    ["country", "country", false],
    ["region", "region", false],
    ["longitude", "longitude", true],
    ["latitude", "latitude", true],
    ["stage", "stage", false],
    ["notes", "notes", false]
];

function textPayload(dataType, valueJson, unit = null) {
    return { source_kind: "text", data_type: dataType, value_json: valueJson, unit };
}

test("all inspector-backed text evidence types map to a field", () => {
    for (const [dataType, field] of CARD_CASES) {
        const result = buildEvidenceBackfillPatch(textPayload(dataType, `  value-${dataType}  `), {
            id: "s1",
            geo_context_id: null,
            geo_context_snapshot: null
        });
        assert.deepEqual(result, {
            patch: { [field]: `value-${dataType}` },
            draftFields: [field]
        }, dataType);
    }

    for (const [dataType, geoField, numeric] of GEO_CASES) {
        const raw = numeric ? "12.5" : `value-${dataType}`;
        const expected = numeric ? 12.5 : raw;
        const result = buildEvidenceBackfillPatch(textPayload(dataType, raw), {
            id: "s1",
            geo_context_id: null,
            geo_context_snapshot: { id: "ctx1", sample: "S7" }
        });
        assert.deepEqual(result, {
            patch: {
                geo_context_id: null,
                geo_context_snapshot: { id: "ctx1", sample: "S7", [geoField]: expected }
            },
            draftFields: [`geo_context_snapshot.${geoField}`]
        }, dataType);
    }

    assert.deepEqual(buildEvidenceBackfillPatch(textPayload("scale", "250"), {
        id: "s1",
        geo_context_id: null,
        geo_context_snapshot: null
    }), {
        patch: { scale_value: "250", scale_unit: "μm" },
        draftFields: ["scale_value", "scale_unit"]
    });
});

test("scale evidence normalizes supported units and defaults to micrometers", () => {
    const card = { id: "s1", geo_context_id: null, geo_context_snapshot: null };
    for (const [input, expected] of [["nm", "nm"], ["um", "μm"], ["µm", "μm"], ["mm", "mm"]]) {
        assert.deepEqual(buildEvidenceBackfillPatch(textPayload("scale", "10", input), card), {
            patch: { scale_value: "10", scale_unit: expected },
            draftFields: ["scale_value", "scale_unit"]
        });
    }
});

test("locality preserves raw text without deriving country or coordinates", () => {
    const card = {
        id: "s1",
        geo_context_id: null,
        geo_context_snapshot: { country: "Existing country", longitude: 10, latitude: 20 }
    };
    assert.deepEqual(buildEvidenceBackfillPatch(textPayload("locality", "City, 12.3 N, 45.6 E"), card), {
        patch: { locality: "City, 12.3 N, 45.6 E" },
        draftFields: ["locality"]
    });
    assert.equal(card.geo_context_snapshot.country, "Existing country");
});

test("geo evidence detaches a shared context into an independent snapshot", () => {
    const shared = { id: "shared", formation: "Old formation", sample: "S7", notes: "shared" };
    const card = { id: "s1", geo_context_id: "shared", geo_context_snapshot: null };
    const result = buildEvidenceBackfillPatch(
        textPayload("formation", "New formation"),
        card,
        { shared },
        { createId: () => "ctx-new" }
    );
    assert.deepEqual(result, {
        patch: {
            geo_context_id: null,
            geo_context_snapshot: {
                id: "ctx-new",
                formation: "New formation",
                sample: "S7",
                notes: "shared"
            }
        },
        draftFields: ["geo_context_snapshot.formation"]
    });
    assert.deepEqual(shared, { id: "shared", formation: "Old formation", sample: "S7", notes: "shared" });
    assert.equal(card.geo_context_id, "shared");
});

test("geo evidence falls back to a snapshot or legacy inline context when the shared context has no values", () => {
    const contexts = {
        empty: {},
        idOnly: { id: "idOnly" }
    };
    for (const sharedId of ["empty", "idOnly"]) {
        const snapshotResult = buildEvidenceBackfillPatch(
            textPayload("formation", "New formation"),
            {
                id: "s1",
                geo_context_id: sharedId,
                geo_context_snapshot: { id: "snapshot", sample: "S7" }
            },
            contexts,
            { createId: () => "ctx-new" }
        );
        assert.deepEqual(snapshotResult, {
            patch: {
                geo_context_id: null,
                geo_context_snapshot: { id: "ctx-new", sample: "S7", formation: "New formation" }
            },
            draftFields: ["geo_context_snapshot.formation"]
        });

        const inlineResult = buildEvidenceBackfillPatch(
            textPayload("formation", "New formation"),
            {
                id: "s1",
                geo_context_id: sharedId,
                geo_context_snapshot: {},
                geo_context: { id: "inline", sample: "S8" }
            },
            contexts,
            { createId: () => "ctx-new" }
        );
        assert.deepEqual(inlineResult, {
            patch: {
                geo_context_id: null,
                geo_context_snapshot: { id: "ctx-new", sample: "S8", formation: "New formation" }
            },
            draftFields: ["geo_context_snapshot.formation"]
        });
    }
});

test("geo evidence preserves a legacy inline geo context when creating a snapshot", () => {
    const card = {
        id: "s1",
        geo_context_id: null,
        geo_context_snapshot: null,
        geo_context: { id: "inline", formation: "Old formation", sample: "S7", notes: "inline" }
    };
    const result = buildEvidenceBackfillPatch(textPayload("formation", "New formation"), card);
    assert.deepEqual(result, {
        patch: {
            geo_context_id: null,
            geo_context_snapshot: {
                id: "inline",
                formation: "New formation",
                sample: "S7",
                notes: "inline"
            }
        },
        draftFields: ["geo_context_snapshot.formation"]
    });
});

test("geo evidence ignores an empty snapshot and preserves legacy inline fields", () => {
    const card = {
        id: "s1",
        geo_context_id: null,
        geo_context_snapshot: {},
        geo_context: { id: "inline", formation: "Old formation", sample: "S7" }
    };
    const result = buildEvidenceBackfillPatch(textPayload("formation", "New formation"), card);
    assert.deepEqual(result, {
        patch: {
            geo_context_id: null,
            geo_context_snapshot: { id: "inline", formation: "New formation", sample: "S7" }
        },
        draftFields: ["geo_context_snapshot.formation"]
    });
});

test("removed, non-text, unknown, empty and non-string values do not backfill", () => {
    const card = { id: "s1", geo_context_id: null, geo_context_snapshot: null };
    assert.equal(buildEvidenceBackfillPatch(textPayload("taxon", "Genus species"), card), null);
    assert.equal(buildEvidenceBackfillPatch(textPayload("age_range", "Carnian"), card), null);
    assert.equal(buildEvidenceBackfillPatch({ source_kind: "chart", data_type: "genus", value_json: "Genus" }, card), null);
    assert.equal(buildEvidenceBackfillPatch(textPayload("coordinates", "1,2"), card), null);
    assert.equal(buildEvidenceBackfillPatch(textPayload("genus", "   "), card), null);
    assert.equal(buildEvidenceBackfillPatch(textPayload("genus", 123), card), null);
});

test("specimen evidence card fields match the flat inspector model", () => {
    assert.deepEqual(SPECIMEN_EVIDENCE_CARD_FIELDS, [
        "author",
        "family",
        "genus",
        "species",
        "figure_label",
        "specimen_number",
        "occurrence",
        "locality",
        "lithology",
        "measurement",
        "table_cell",
        "other",
        "scale_value",
        "scale_unit"
    ]);
});
