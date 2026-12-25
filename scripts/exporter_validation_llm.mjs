import fs from "node:fs/promises";
import path from "node:path";
import { Workbook, SpreadsheetFile, FileBlob } from "@oai/artifact-tool";

const dossier = process.argv[2];
if (!dossier) throw new Error("Indiquer le dossier de l'expérience.");
const data = JSON.parse(await fs.readFile(path.join(dossier, "donnees_excel.json"), "utf8"));
const workbook = Workbook.create();
const synthese = workbook.worksheets.add("Synthèse");
const comparaison = workbook.worksheets.add("Comparaison");
const arbitrage = workbook.worksheets.add("Arbitrage");
const annotations = workbook.worksheets.add("Annotations");
const m = data.metriques;
const simule = data.mode === "simule";
const titre = simule ? "Pilote simulé — aucune annotation réelle" : data.mode === "reevaluation_reelle" ? "Pilote réel — validation par champ (hors ligne)" : data.mode === "preparation_cache_reel" ? "Corpus préparé — avis réels en cache uniquement" : "Annotations automatiques — à relire";

const safe = (value) => typeof value === "string" && /^[=+\-@\t\r]/.test(value) ? "'" + value : (value ?? null);
function lettreColonne(n) {
  let rep = "";
  for (; n > 0; n = Math.floor((n - 1) / 26)) rep = String.fromCharCode(65 + (n - 1) % 26) + rep;
  return rep;
}
function tableau(sheet, rows, keys, labels, name, widths) {
  const values = [labels, ...rows.map(row => keys.map(key => safe(row[key])))];
  const range = sheet.getRangeByIndexes(0, 0, values.length, keys.length);
  range.values = values;
  range.format.font = { name: "Arial", size: 10, color: "#172B4D" };
  const header = sheet.getRangeByIndexes(0, 0, 1, keys.length);
  header.format = { fill: "#DFEAF7", font: { name: "Arial", bold: true, color: "#193B65", size: 10 }, wrapText: true, rowHeight: 35 };
  widths.forEach((width, col) => sheet.getRangeByIndexes(0, col, Math.max(2, values.length), 1).format.columnWidth = width);
  if (rows.length) {
    const table = sheet.tables.add(`A1:${lettreColonne(keys.length)}${values.length}`, true, name);
    table.showFilterButton = true;
  }
  sheet.freezePanes.freezeRows(1);
}

synthese.showGridLines = false;
synthese.getRange("A1:A35").format.columnWidth = 2;
synthese.getRange("B2:F2").format.borders = { bottom: { style: "thin", color: "#B7CAE3" } };
synthese.getRange("B2").values = [[titre]];
synthese.getRange("B2:F2").format.font = { name: "Arial", size: 16, bold: true, color: "#193B65" };
synthese.getRange("B2").format.rowHeight = 30;
synthese.getRange("B3").values = [["Synthèse"]];
synthese.getRange("B5:C10").values = [
  ["Indicateur", "Valeur"], ["Tickets du lot", m.tickets], ["Paires d'avis valides", m.paires_valides],
  ["Tickets avec au moins un contrôle humain", m.intervention_humaine_ciblee], ["Validations humaines réalisées", 0],
  ["Accord complet entre les avis", m.taux_concordance_complete],
];
synthese.getRange("C10").setNumberFormat("0.0%");
synthese.getRange("B12:F17").values = [
  ["Champ", "Paires valides", "Accords", "Concordance", "Kappa de Cohen"],
  ...Object.entries(m.champs).map(([k, v]) => [k.replaceAll("_", " "), v.n, v.accords, v.taux_concordance, v.kappa]),
];
synthese.getRange("E13:E17").setNumberFormat("0.0%");
synthese.getRange("F13:F17").setNumberFormat("0.000");
const statuts = Object.entries(m.statuts);
synthese.getRangeByIndexes(19, 1, statuts.length + 1, 2).values = [[m.dimensions ? "Statut de catégorie" : "Statut de comparaison", "Tickets"], ...statuts];
const tech = Object.entries(m.technique);
synthese.getRange("B28:F30").values = [["Fournisseur", "Tentatives", "Tokens entrée", "Tokens sortie", "Coût estimé USD"],
  ...tech.map(([p, r]) => [p, r.tentatives, r.tokens_entree_connus, r.tokens_sortie_connus, r.cout_estime_usd_connu])];
synthese.getRange("F29:F30").setNumberFormat("0.0000");
synthese.getRange("B32").values = [[simule ? "Les tokens et coûts sont fictifs. Dépense d'annotation réelle : 0 USD." : ["reevaluation_reelle","preparation_cache_reel"].includes(data.mode) ? "Usages historiques du cache. Nouveaux appels et coût additionnel : 0." : "Montants estimés à partir des usages connus."]];
synthese.getRange("B33").values = [["L'accord de deux modèles n'établit aucune vérité scientifique."]];
synthese.getRange("B1:B35").format.columnWidth = 67;
synthese.getRange("C1:F35").format.columnWidth = 19;
synthese.getRange("B5:F33").format.font = { name: "Arial", size: 10, color: "#172B4D" };
for (const r of ["B5:C5", "B12:F12", "B20:C20", "B28:F28"]) {
  synthese.getRange(r).format = { fill: "#DFEAF7", font: { bold: true, color: "#193B65", name: "Arial", size: 10 } };
}

const baseKeys = ["ticket_id", "source", "group_id", "categorie_candidate", "priorite_candidate"];
const decisionKeys = m.dimensions ? Object.keys(m.dimensions).flatMap(d => [`statut_${d}`, `proposition_${d}`, `action_${d}`]) : ["statut_comparaison"];
const keys = [...baseKeys, ...decisionKeys, "accord_champs", "intervention_humaine_ciblee", "motif_relecture",
  "gemini_statut", "gemini_categorie", "gemini_impact", "gemini_urgence", "gemini_priorite", "gemini_qualite_traduction", "gemini_justification", "gemini_ambiguites", "gemini_informations_manquantes",
  "groq_statut", "groq_categorie", "groq_impact", "groq_urgence", "groq_priorite", "groq_qualite_traduction", "groq_justification", "groq_ambiguites", "groq_informations_manquantes", "validation_humaine", "mode"];
const labels = keys.map(k => k.replaceAll("_", " "));
if (m.dimensions) keys.push("statut_methode_initiale", "intervention_methode_initiale", "motif_methode_initiale", "impact_inconnu_observe", "urgence_inconnue_observe");
const widths = keys.map(k => k === "ticket_id" ? 38 : k === "group_id" ? 36 : /statut|action/.test(k) ? 38 : /justification|motif|ambiguites|manquantes/.test(k) ? 52 : /categorie|proposition/.test(k) ? 29 : 20);
tableau(comparaison, data.comparaison, keys, labels, "ComparaisonLLM", widths);
tableau(arbitrage, data.comparaison.filter(r => r.intervention_humaine_ciblee), keys, labels, "ArbitragesLLM", widths);
const annKeys = [...new Set(data.annotations.flatMap(row => Object.keys(row)))];
tableau(annotations, data.annotations, annKeys, annKeys.map(k => k.replaceAll("_", " ")), "AnnotationsLLM", annKeys.map(k => k.includes("empreinte") ? 32 : k.includes("justification") ? 55 : k === "ticket_id" ? 38 : 22));
if (m.dimensions) {
  const charges = workbook.worksheets.add("Charge par champ");
  const chargeKeys = ["dimension", "applicables", "arbitrages_cibles", "clarifications", "controles_echantillonnes", "controles_groupement", "charge_humaine_estimee", "avis_manquants", "inconnus_observes", "recalculs_automatiques_différés"];
  const chargeRows = Object.entries(m.dimensions).map(([dimension, v]) => ({dimension, ...v}));
  tableau(charges, chargeRows, chargeKeys, chargeKeys.map(k => k.replaceAll("_", " ")), "ChargesDimensions", [23,16,22,20,25,25,25,20,20,29]);
  const actions = workbook.worksheets.add("Actions par champ");
  const actionKeys = ["ticket_id", "group_id", "dimension", "statut", "action", "proposition", "gemini", "groq", "candidate", "intervention_humaine", "validation_humaine"];
  tableau(actions, data.actions_dimensions, actionKeys, actionKeys.map(k => k.replaceAll("_", " ")), "ActionsDimensions", [38,32,18,42,40,28,28,28,28,24,22]);
  const historique = workbook.worksheets.add("Méthode initiale");
  const avant = Object.entries(m.methode_initiale.statuts).map(([statut, tickets]) => ({statut,tickets}));
  tableau(historique, avant, ["statut","tickets"], ["Statut initial global","Tickets"], "StatutsInitiaux", [58,18]);
  historique.getRange("A9:B10").values = [["Tickets initialement ciblés",m.methode_initiale.intervention_humaine_ciblee],["Validation humaine réelle",0]];
}
if (m.couverture_corpus) {
  const feuille = workbook.worksheets.add("Couverture corpus");
  const c = m.couverture_corpus;
  const rows = [
    {indicateur:"Tickets du corpus", valeur:c.tickets}, {indicateur:"Tickets admissibles",valeur:c.admissibles},
    {indicateur:"Tickets isolés pour confidentialité",valeur:c.isoles_confidentialite},
    {indicateur:"Avis réels valides",valeur:c.avis_valides}, {indicateur:"Emplacements d'avis",valeur:c.emplacements_avis},
    {indicateur:"Paires valides",valeur:c.paires_valides}, {indicateur:"Catégories en consensus provisoire",valeur:c.consensus_categorie},
    {indicateur:"Nouveaux appels Gemini",valeur:m.execution.nouveaux_appels.gemini || 0},
    {indicateur:"Nouveaux appels Groq",valeur:m.execution.nouveaux_appels.groq || 0},
    {indicateur:"Validations humaines définitives",valeur:0}
  ];
  tableau(feuille,rows,["indicateur","valeur"],["Indicateur","Valeur"],"CouvertureCorpus",[49,18]);
  feuille.getRange("A14:B14").values=[["Catégorie automatique provisoire","Tickets"]];
  const distribution=Object.entries(c.distribution_categories_provisoires);
  feuille.getRangeByIndexes(14,0,distribution.length,2).values=distribution;
  feuille.getRange("A14:B14").format={fill:"#DFEAF7",font:{bold:true,color:"#193B65",name:"Arial",size:10}};
}

workbook.recalculate();
const sortie = path.join(dossier, "comparaison.xlsx");
const xlsx = await SpreadsheetFile.exportXlsx(workbook);
await xlsx.save(sortie);
const rouvert = await SpreadsheetFile.importXlsx(await FileBlob.load(sortie));
const controle = rouvert.worksheets.getItem("Synthèse").getRange("C6:C9").values.flat();
if (controle[0] !== m.tickets || controle[1] !== m.paires_valides || controle[2] !== m.intervention_humaine_ciblee || controle[3] !== 0) {
  throw new Error("Réouverture XLSX : compteurs de synthèse non conformes.");
}
console.log("Comparaison XLSX vérifiée", sortie);
