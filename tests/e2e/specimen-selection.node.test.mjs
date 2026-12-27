import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import vm from "node:vm";

const appSource = fs.readFileSync(new URL("../../web/js/annotation/app.js", import.meta.url), "utf8");

function extractFunction(source, name) {
    const match = new RegExp("(?:async\\s+)?function\\s+" + name + "\\s*\\(").exec(source);
    if (!match) throw new Error("Function not found: " + name);
    const start = match.index;
    const rest = source.slice(start + 1);
    const next = /\n(?:async\s+)?function\s+/.exec(rest);
    return next ? source.slice(start, start + 1 + next.index) : source.slice(start);
}

const selectionFunctions = [
    "pageIdFor",
    "specimenPageNo",
    "specimenCardsForDocument",
    "specimenCardsForPage",
    "ensureSelectionForCurrentPage"
].map((name) => extractFunction(appSource, name)).join("\n\n");

const specimenCards = {
    "card-page-1": { id: "card-page-1", page_id: "p1" },
    "card-page-2": { id: "card-page-2", page_id: "p2" }
};

function ensureSelection({ currentPage, selectedSpecimenId }) {
    const context = vm.createContext({
        currentPage,
        selectedSpecimenId,
        annotationState: { specimen_cards: specimenCards }
    });
    vm.runInContext(selectionFunctions, context);
    context.ensureSelectionForCurrentPage();
    return context.selectedSpecimenId;
}

test("page navigation preserves a valid selection when the target page has another card", () => {
    assert.equal(ensureSelection({ currentPage: 2, selectedSpecimenId: "card-page-1" }), "card-page-1");
});

test("page navigation selects the target page default when no card is selected", () => {
    assert.equal(ensureSelection({ currentPage: 2, selectedSpecimenId: null }), "card-page-2");
});

test("page navigation replaces a missing selected card with the target page default", () => {
    assert.equal(ensureSelection({ currentPage: 2, selectedSpecimenId: "removed-card" }), "card-page-2");
});

test("page navigation falls back to the document default when the target page has no cards", () => {
    assert.equal(ensureSelection({ currentPage: 3, selectedSpecimenId: null }), "card-page-1");
});
