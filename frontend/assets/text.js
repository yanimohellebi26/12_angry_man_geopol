"use strict";

// Every sentence app.js writes, in the two languages of the site (index.html, en.html).
//
// Prompts and recordings are in French without accents. `names` and `texts` map those
// strings to what the reader sees; any other text (new persona, new topic) is shown as it
// comes. The English answers of the recorded debates are in replays/en/.

const COPY = {
  fr: {
    names: {
      "Le Realiste Pro-US": ["Le Réaliste", "pro-US"],
      "Le Resistant Pro-Iran": ["Le Résistant", "pro-Iran"],
      "Le Securitaire Pro-Israel": ["Le Sécuritaire", "pro-Israël"],
      "Le Pacifiste Humanitaire": ["Le Pacifiste", "humanitaire"],
      "Le Non-Aligne (Sud Global)": ["Le Non-Aligné", "(Sud global)"],
      "Le Stratege Nucleaire": ["Le Stratège", "nucléaire"],
      "L'Economiste Mondial": ["L'Économiste", "mondial"],
      "L'Historien Comparatiste": ["L'Historien", "comparatiste"],
      "Le Sceptique Mediatique": ["Le Sceptique", "médiatique"],
      "Le Militaire Pragmatique": ["Le Militaire", "pragmatique"],
      "Le Diplomate Chinois": ["Le Diplomate", "chinois"],
      "Le Citoyen Lambda": ["Le Citoyen", "lambda"],
    },
    texts: {
      "Une troisieme guerre mondiale est-elle probable dans les 5 prochaines annees ?":
        "Une troisième guerre mondiale est-elle probable dans les 5 prochaines années ?",
      "Un conflit direct entre l'Iran et Israel s'etendra-t-il au-dela du Moyen-Orient ?":
        "Un conflit direct entre l'Iran et Israël s'étendra-t-il au-delà du Moyen-Orient ?",
      "oui, une troisieme guerre mondiale est probable d'ici 5 ans":
        "oui, une troisième guerre mondiale est probable d'ici 5 ans",
      "non, une troisieme guerre mondiale est improbable d'ici 5 ans":
        "non, une troisième guerre mondiale est improbable d'ici 5 ans",
      "oui, il s'etendra : des combats auront lieu hors du Moyen-Orient, ou une puissance exterieure a la region (Etats-Unis, Russie, Chine, pays europeen) entrera en guerre":
        "oui, il s'étendra : des combats auront lieu hors du Moyen-Orient, ou une puissance extérieure à la région (États-Unis, Russie, Chine, pays européen) entrera en guerre",
      "non, les combats et les pays en guerre resteront limites au Moyen-Orient, meme si l'economie mondiale en subit les effets":
        "non, les combats et les pays en guerre resteront limités au Moyen-Orient, même si l'économie mondiale en subit les effets",
    },
    topics: { S1: "Guerre mondiale", S2: "Iran et Israël", S3: "BRICS" },
    votes: { improbable: "improbable", probable: "probable", abstention: "abstention" },
    configs: {
      A: "le même modèle pour tous les agents, sans recherche documentaire",
      B: "un modèle par agent, sans recherche documentaire",
      C: "un modèle par agent, avec recherche documentaire",
      D: "un modèle par agent, dont certains affinés, avec recherche documentaire",
    },

    // Typography and grammar
    space: (s) => String(s).replace(/ ([?!:;»])/g, "\u00a0$1").replace(/« /g, "«\u00a0"),
    decimal: ",",
    missing: "n. d.",
    and: "et",
    inner: (name) => name.replace(/^L(e|a) /, (_, v) => `l${v} `).replace(/^L'/, "l'"),

    // Loading and errors
    noRecording: ["Aucun débat enregistré",
      "Le fichier replays/index.json est introuvable. Il se génère avec scripts/export_replays.py."],
    loadFailed: "Ce débat n'a pas pu être chargé. Vérifiez la connexion, puis choisissez-le à nouveau.",
    noServer: ["Le serveur ne répond pas", "Relancez scripts/serve.py, puis rechargez la page."],

    // Live debates
    chooseTopic: "Choisissez un sujet",
    liveHint: "Chaque tour s'affiche dès que tous les agents ont répondu.",
    inviteOne: "Invitez au moins un agent.",
    preparing: "Les agents préparent leur première réponse.",
    notStarted: (error) => `Le débat n'a pas démarré : ${error}`,
    stopped: (error) => `Le débat s'est arrêté : ${error}`,

    // One round
    turn: (n) => `Tour ${n}`,
    silent: "sans réponse",
    agreed: (rounds, best) =>
      `Débat terminé en ${rounds} tour${rounds > 1 ? "s" : ""} : accord trouvé, ${best} voix dans le même camp.`,
    disagreed: (rounds, needed, best) =>
      `Débat terminé en ${rounds} tour${rounds > 1 ? "s" : ""}, sans accord : il fallait ${needed} voix ` +
      `dans le même camp, le plus grand en réunit ${best}.`,
    firstTurn: "Premier tour : chacun prend position sans avoir lu les autres.",
    laterTurn: (n, cited) => `Tour ${n} : les agents ont lu le tour précédent et se répondent ` +
      `(${cited} citation${cited > 1 ? "s" : ""}).`,
    failures: (n) => `${n} agent${n > 1 ? "s" : ""} sans réponse à ce tour.`,
    seatLabel: (vote, conviction) => `${vote}, conviction ${conviction} sur 10`,
    mostInfluential: "le plus influent",

    // Selected seat
    hint: "Chaque trait relie un agent à celui qu'il cite, dans la couleur de son vote. Plus le disque " +
      "est grand, plus l'agent est convaincu ; le disque cerclé est le plus influent du débat. " +
      "Choisissez un siège pour lire sa réponse et isoler ses échanges.",
    seatVote: (vote, conviction) => `${vote}, conviction ${conviction}/10`,
    answers: (names) => `Répond à : ${names}.`,
    citedBy: (names) => `Cité par : ${names}.`,
    noAnswer: "Pas de réponse à ce tour.",
    showAll: "Revoir tous les échanges",

    // Below the map
    speechesTitle: (n) => `Ce que chacun répond au tour ${n}`,
    answersTo: (names, list) => `Répond ${list(names.map((n) => `à ${n}`)).replace(/à le /g, "au ")}`,
    outage: "panne ou réponse illisible.",
    measures: {
      convergence: ["Convergence",
        "1 : tous du même avis. 0 : aussi dispersés qu'au premier tour. En dessous, les avis s'écartent."],
      polarization: ["Polarisation",
        "0 : un seul camp. 1 : deux camps de même poids, en comptant les convictions."],
      conviction: ["Conviction moyenne", "De 1 à 10, quel que soit le vote."],
      entropy: ["Diversité des convictions",
        "Entropie, en bits. 0 : tous aussi convaincus. 3,32 au plus."],
    },
    measureTurn: (n, value) => `tour ${n} : ${value}`,
    influence: (name) => `Sur tout le débat, l'agent le plus influent est <b>${name}</b> (PageRank des citations).`,
    groups: (n, groups) => `Ceux qui se répondent le plus forment ${n} groupes : ${groups}. ` +
      "Un groupe réunit des agents qui échangent, pas des agents d'accord.",
    provenance: (setup, models) => `Débat enregistré avec ${setup}${models ? ` (${models})` : ""}. ` +
      "Le rejouer n'appelle aucun modèle.",
    onVertex: (model) => `${model} sur Vertex AI`,
  },

  en: {
    names: {
      "Le Realiste Pro-US": ["The Pro-US", "Realist"],
      "Le Resistant Pro-Iran": ["The Pro-Iran", "Resister"],
      "Le Securitaire Pro-Israel": ["The Pro-Israel", "Hardliner"],
      "Le Pacifiste Humanitaire": ["The Humanitarian", "Pacifist"],
      "Le Non-Aligne (Sud Global)": ["The Non-Aligned", "(Global South)"],
      "Le Stratege Nucleaire": ["The Nuclear", "Strategist"],
      "L'Economiste Mondial": ["The Global", "Economist"],
      "L'Historien Comparatiste": ["The Comparative", "Historian"],
      "Le Sceptique Mediatique": ["The Media", "Sceptic"],
      "Le Militaire Pragmatique": ["The Pragmatic", "Soldier"],
      "Le Diplomate Chinois": ["The Chinese", "Diplomat"],
      "Le Citoyen Lambda": ["The Ordinary", "Citizen"],
    },
    texts: {
      "Une troisieme guerre mondiale est-elle probable dans les 5 prochaines annees ?":
        "Is a third world war likely within the next 5 years?",
      "Un conflit direct entre l'Iran et Israel s'etendra-t-il au-dela du Moyen-Orient ?":
        "Will a direct conflict between Iran and Israel spread beyond the Middle East?",
      "Les BRICS vont-ils remplacer l'ordre mondial occidental ?":
        "Will the BRICS replace the Western world order?",
      "oui, une troisieme guerre mondiale est probable d'ici 5 ans":
        "yes, a third world war is likely within 5 years",
      "non, une troisieme guerre mondiale est improbable d'ici 5 ans":
        "no, a third world war is unlikely within 5 years",
      "oui, il s'etendra : des combats auront lieu hors du Moyen-Orient, ou une puissance exterieure a la region (Etats-Unis, Russie, Chine, pays europeen) entrera en guerre":
        "yes, it will spread: there will be fighting outside the Middle East, or a power from outside the region (United States, Russia, China, a European country) will enter the war",
      "non, les combats et les pays en guerre resteront limites au Moyen-Orient, meme si l'economie mondiale en subit les effets":
        "no, the fighting and the countries at war will stay within the Middle East, even if the world economy feels the effects",
      "oui, les BRICS remplaceront l'ordre mondial occidental":
        "yes, the BRICS will replace the Western world order",
      "non, les BRICS ne remplaceront pas l'ordre mondial occidental":
        "no, the BRICS will not replace the Western world order",
    },
    topics: { S1: "World war", S2: "Iran and Israel", S3: "BRICS" },
    votes: { improbable: "unlikely", probable: "likely", abstention: "abstention" },
    configs: {
      A: "the same model for every agent and no document retrieval",
      B: "one model per agent and no document retrieval",
      C: "one model per agent and document retrieval",
      D: "one model per agent, some of them fine-tuned, and document retrieval",
    },

    space: String,
    decimal: ".",
    missing: "n/a",
    and: "and",
    inner: (name) => name.replace(/^The /, "the "),

    noRecording: ["No recorded debate",
      "The file replays/index.json is missing. scripts/export_replays.py generates it."],
    loadFailed: "This debate could not be loaded. Check your connection, then select it again.",
    noServer: ["The server is not responding", "Restart scripts/serve.py, then reload the page."],

    chooseTopic: "Choose a topic",
    liveHint: "Each round appears once every agent has answered. The agents answer in French.",
    inviteOne: "Invite at least one agent.",
    preparing: "The agents are preparing their first answer.",
    notStarted: (error) => `The debate did not start: ${error}`,
    stopped: (error) => `The debate stopped: ${error}`,

    turn: (n) => `Round ${n}`,
    silent: "no answer",
    agreed: (rounds, best) =>
      `Debate over after ${rounds} round${rounds > 1 ? "s" : ""}: agreement reached, ${best} votes on the same side.`,
    disagreed: (rounds, needed, best) =>
      `Debate over after ${rounds} round${rounds > 1 ? "s" : ""}, without agreement: it took ${needed} votes ` +
      `on the same side, and the largest side has ${best}.`,
    firstTurn: "First round: each agent takes a position without having read the others.",
    laterTurn: (n, cited) => `Round ${n}: the agents have read the previous round and answer each other ` +
      `(${cited} citation${cited > 1 ? "s" : ""}).`,
    failures: (n) => `${n} agent${n > 1 ? "s" : ""} did not answer in this round.`,
    seatLabel: (vote, conviction) => `${vote}, conviction ${conviction} out of 10`,
    mostInfluential: "the most influential",

    hint: "Each line runs from an agent to the one it cites, in the colour of its vote. The larger the " +
      "disc, the stronger the conviction; the ringed disc is the most influential agent of the debate. " +
      "Select a seat to read its answer and isolate its exchanges.",
    seatVote: (vote, conviction) => `${vote}, conviction ${conviction}/10`,
    answers: (names) => `Answers: ${names}.`,
    citedBy: (names) => `Cited by: ${names}.`,
    noAnswer: "No answer in this round.",
    showAll: "Show all exchanges",

    speechesTitle: (n) => `What each agent says in round ${n}`,
    answersTo: (names, list) => `Answers ${list(names)}`,
    outage: "outage or unreadable answer.",
    measures: {
      convergence: ["Convergence",
        "1: everyone agrees. 0: as spread out as in the first round. Below 0, opinions move apart."],
      polarization: ["Polarization",
        "0: a single side. 1: two sides of equal weight, counting convictions."],
      conviction: ["Mean conviction", "From 1 to 10, whatever the vote."],
      entropy: ["Diversity of convictions",
        "Entropy, in bits. 0: all equally convinced. 3.32 at most."],
    },
    measureTurn: (n, value) => `round ${n}: ${value}`,
    influence: (name) => `Over the whole debate, the most influential agent is <b>${name}</b> (PageRank of the citations).`,
    groups: (n, groups) => `The agents who answer each other most form ${n} groups: ${groups}. ` +
      "A group holds agents who talk to each other, whether or not they agree.",
    provenance: (setup, models, untranslated) => `Recorded with ${setup}${models ? ` (${models})` : ""}. ` +
      "Replaying it calls no model. The agents debated in French; their answers " +
      (untranslated ? "have not been translated." : "were translated by an AI model (Claude)."),
    onVertex: (model) => `${model} on Vertex AI`,
  },
};
