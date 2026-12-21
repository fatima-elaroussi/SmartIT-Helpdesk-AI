-- Migration additive. Les neuf colonnes V1 sont conservées telles quelles.
ALTER TABLE tickets ADD COLUMN modalite TEXT CHECK (modalite IN ('texte', 'audio', 'image'));
ALTER TABLE tickets ADD COLUMN confirme_le TEXT;
ALTER TABLE tickets ADD COLUMN statut_extraction TEXT CHECK (statut_extraction IN ('acceptee', 'rejetee'));
ALTER TABLE tickets ADD COLUMN cle_creation TEXT;
CREATE UNIQUE INDEX idx_cle_creation_ticket ON tickets(cle_creation) WHERE cle_creation IS NOT NULL;

CREATE TABLE analyses_ia (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id INTEGER NOT NULL REFERENCES tickets(id) ON DELETE CASCADE,
    horodatage TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    version_modele_ml TEXT,
    categorie_ml TEXT,
    confiance_ml REAL CHECK (confiance_ml BETWEEN 0 AND 1),
    seuil_ml REAL NOT NULL CHECK (seuil_ml BETWEEN 0 AND 1),
    routage_initial TEXT NOT NULL,
    decision_routage TEXT NOT NULL,
    categorie_proposee TEXT,
    categorie_gemini TEXT,
    statut_gemini TEXT,
    statut_assistance TEXT NOT NULL,
    reponses_gemini INTEGER CHECK (reponses_gemini >= 0),
    etat_rag TEXT NOT NULL,
    impact TEXT CHECK (impact IN ('faible', 'modéré', 'fort')),
    urgence TEXT CHECK (urgence IN ('faible', 'moyenne', 'haute')),
    priorite_ml TEXT CHECK (priorite_ml IN ('Basse', 'Moyenne', 'Haute')),
    priorite_metier TEXT NOT NULL CHECK (priorite_metier IN ('Basse', 'Moyenne', 'Haute', 'À vérifier')),
    UNIQUE (id, ticket_id)
) STRICT;

CREATE TABLE sources_rag (
    analyse_id INTEGER NOT NULL REFERENCES analyses_ia(id) ON DELETE CASCADE,
    rang INTEGER NOT NULL CHECK (rang > 0),
    kb_id TEXT NOT NULL CHECK (length(kb_id) BETWEEN 1 AND 48),
    version TEXT NOT NULL CHECK (length(version) BETWEEN 1 AND 64),
    score REAL NOT NULL CHECK (score > 0 AND score <= 1),
    utilisee INTEGER NOT NULL CHECK (utilisee IN (0, 1)),
    PRIMARY KEY (analyse_id, rang),
    UNIQUE (analyse_id, kb_id, version)
) STRICT;

CREATE TABLE validations_humaines (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id INTEGER NOT NULL REFERENCES tickets(id) ON DELETE CASCADE,
    analyse_id INTEGER,
    horodatage TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    technicien TEXT NOT NULL CHECK (length(technicien) BETWEEN 1 AND 64),
    categorie TEXT,
    priorite TEXT CHECK (priorite IN ('Basse', 'Moyenne', 'Haute')),
    justification TEXT NOT NULL CHECK (length(justification) BETWEEN 1 AND 1500),
    reponse_finale TEXT,
    CHECK (categorie IS NOT NULL OR priorite IS NOT NULL OR reponse_finale IS NOT NULL),
    UNIQUE (id, ticket_id),
    FOREIGN KEY (analyse_id, ticket_id) REFERENCES analyses_ia(id, ticket_id) ON DELETE CASCADE
) STRICT;

CREATE TABLE historique_evenements (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id INTEGER NOT NULL REFERENCES tickets(id) ON DELETE CASCADE,
    analyse_id INTEGER,
    validation_id INTEGER,
    horodatage TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    evenement TEXT NOT NULL CHECK (evenement IN (
        'importe_v1', 'cree', 'analyse_enregistree', 'sources_enregistrees', 'decision_humaine', 'statut_modifie'
    )),
    acteur TEXT,
    statut_avant TEXT,
    statut_apres TEXT,
    motif TEXT,
    FOREIGN KEY (analyse_id, ticket_id) REFERENCES analyses_ia(id, ticket_id) ON DELETE CASCADE,
    FOREIGN KEY (validation_id, ticket_id) REFERENCES validations_humaines(id, ticket_id) ON DELETE CASCADE
) STRICT;

CREATE INDEX idx_analyses_ticket ON analyses_ia(ticket_id, id DESC);
CREATE INDEX idx_validations_ticket ON validations_humaines(ticket_id, id DESC);
CREATE INDEX idx_evenements_ticket ON historique_evenements(ticket_id, id);
CREATE INDEX idx_tickets_statut ON tickets(statut);

CREATE TRIGGER analyses_en_ajout_seul BEFORE UPDATE ON analyses_ia BEGIN
    SELECT RAISE(ABORT, 'Enregistrer une nouvelle analyse.');
END;
CREATE TRIGGER sources_en_ajout_seul BEFORE UPDATE ON sources_rag BEGIN
    SELECT RAISE(ABORT, 'Enregistrer une nouvelle référence.');
END;
CREATE TRIGGER decisions_en_ajout_seul BEFORE UPDATE ON validations_humaines BEGIN
    SELECT RAISE(ABORT, 'Enregistrer une nouvelle décision.');
END;
CREATE TRIGGER evenements_en_ajout_seul BEFORE UPDATE ON historique_evenements BEGIN
    SELECT RAISE(ABORT, 'Enregistrer un nouvel événement.');
END;

-- Cet horodatage correspond à la migration, jamais à une décision historique.
INSERT INTO historique_evenements (ticket_id, evenement)
SELECT id, 'importe_v1' FROM tickets;
