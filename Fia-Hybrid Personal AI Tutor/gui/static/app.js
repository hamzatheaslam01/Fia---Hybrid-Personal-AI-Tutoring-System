/**
 * FIA — Atmospheric Intelligence
 * Frontend application logic for the Serene Light Interface.
 *
 * Communicates with the Flask backend via REST APIs.
 * Supports cloud (Gemini) and offline (Phi-3) modes.
 */

/* ─── State ──────────────────────────────────────────────────────── */

const state = {
    learner: null,
    activeModel: "none",
    interactionMode: "text",  // "text" | "voice"
    voiceOutputEnabled: false,
    sessionStartTime: null,
    elapsedTimer: null,
    archiveTranscripts: {},
    currentQuizData: null,    // persisted for submission
    voiceAvailable: false,
};

/* ─── DOM References ──────────────────────────────────────────────── */

// Views
const viewWelcome   = document.getElementById("view-welcome");
const viewSession   = document.getElementById("view-session");
const viewStudyLab  = document.getElementById("view-study-lab");

// Welcome screen
const nameInput       = document.getElementById("name-input");
const startBtn        = document.getElementById("start-btn");
const startBtnContent = document.getElementById("start-btn-content");
const startBtnLoading = document.getElementById("start-btn-loading");
const welcomeStatus   = document.getElementById("welcome-status");
const welcomeNameDisp = document.getElementById("welcome-name-display");
const welcomeLevel    = document.getElementById("welcome-level");
const welcomeWeak     = document.getElementById("welcome-weak");
const welcomeConn     = document.getElementById("welcome-connection");
const welcomeSensorIcon = document.getElementById("welcome-sensor-icon");
const topicInput      = document.getElementById("topic-input");
const modeTextBtn     = document.getElementById("mode-text-btn");
const modeVoiceBtn    = document.getElementById("mode-voice-btn");

// Session screen
const chatLog          = document.getElementById("chat-log");
const messageInput     = document.getElementById("message-input");
const sendBtn          = document.getElementById("send-btn");
const voiceBtn         = document.getElementById("voice-btn");
const endSessionBtn    = document.getElementById("end-session-btn");
const sessionLearner   = document.getElementById("session-learner-name");
const sessionSensorBtn = document.getElementById("session-sensor-btn");
const sessionThreadTitle = document.getElementById("session-thread-title");
const voiceOutputBtn   = document.getElementById("voice-output-btn");
const quickStudyBtn    = document.getElementById("quick-study-btn");

// Status bar
const statusDot     = document.getElementById("status-dot");
const statusOnline  = document.getElementById("status-online");
const statusModel   = document.getElementById("status-model");
const statusTurn    = document.getElementById("status-turn");
const statusVram    = document.getElementById("status-vram");
const statusElapsed = document.getElementById("status-elapsed");

// Side nav (session view)
const navSession   = document.getElementById("nav-session");
const navStudy     = document.getElementById("nav-study");
const navAnalytics = document.getElementById("nav-analytics");
const navArchives  = document.getElementById("nav-archives");
const navSettings  = document.getElementById("nav-settings");

// Overlay panels
const panelAnalytics = document.getElementById("panel-analytics");
const panelArchives  = document.getElementById("panel-archives");
const panelSettings  = document.getElementById("panel-settings");
const backdrop       = document.getElementById("overlay-backdrop");

const closeAnalytics = document.getElementById("close-analytics");
const closeArchives  = document.getElementById("close-archives");
const closeSettings  = document.getElementById("close-settings");

// Analytics
const metricSessions = document.getElementById("metric-sessions");
const metricTurns    = document.getElementById("metric-turns");
const metricModels   = document.getElementById("metric-models");
const topicsBars     = document.getElementById("topics-bars");
const strongList     = document.getElementById("strong-list");
const weakList       = document.getElementById("weak-list");

// Archives
const archivesList = document.getElementById("archives-list");

// Settings
const settingVad          = document.getElementById("setting-vad");
const settingMaxSentences = document.getElementById("setting-max-sentences");
const settingWhisperSize  = document.getElementById("setting-whisper-size");
const settingGpuLayers    = document.getElementById("setting-gpu-layers");
const saveSettingsBtn     = document.getElementById("save-settings-btn");
const settingsStatus      = document.getElementById("settings-status");

// Study Lab
const studyBackBtn        = document.getElementById("study-back-btn");
const studyThreadTitle    = document.getElementById("study-thread-title");
const studyQuizBtn        = document.getElementById("study-quiz-btn");
const studyFlashcardsBtn  = document.getElementById("study-flashcards-btn");
const studyRevisionBtn    = document.getElementById("study-revision-btn");
const studyToolsStatus    = document.getElementById("study-tools-status");
const studyToolsOutput    = document.getElementById("study-tools-output");

// Mobile nav (session)
const mobNavChat      = document.getElementById("mob-nav-chat");
const mobNavStudy     = document.getElementById("mob-nav-study");
const mobNavAnalytics = document.getElementById("mob-nav-analytics");
const mobNavMore      = document.getElementById("mob-nav-more");


/* ─── Utilities ───────────────────────────────────────────────────── */

async function api(url, method = "GET", body = null) {
    const opts = {
        method,
        headers: { "Content-Type": "application/json" },
    };
    if (body) opts.body = JSON.stringify(body);

    const resp = await fetch(url, opts);
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Request failed");
    return data;
}

function formatTime(seconds) {
    const m = Math.floor(seconds / 60);
    const s = Math.floor(seconds % 60);
    return `${m}:${String(s).padStart(2, "0")}`;
}

function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
}

function timeAgo(isoStr) {
    if (!isoStr) return "—";
    const diff = Date.now() - new Date(isoStr).getTime();
    const mins = Math.floor(diff / 60000);
    if (mins < 1) return "just now";
    if (mins < 60) return `${mins}m ago`;
    const hrs = Math.floor(mins / 60);
    if (hrs < 24) return `${hrs}h ago`;
    const days = Math.floor(hrs / 24);
    return `${days}d ago`;
}

function formatDate(isoStr) {
    if (!isoStr) return "—";
    const d = new Date(isoStr);
    return d.toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" });
}

function formatTimestamp(isoStr) {
    if (!isoStr) return "";
    const d = new Date(isoStr);
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function updateVoiceOutputButton() {
    if (!voiceOutputBtn) return;
    if (state.voiceOutputEnabled) {
        voiceOutputBtn.classList.add("bg-primary", "text-white", "shadow-[0_0_0_4px_rgba(73,85,179,0.15)]");
        voiceOutputBtn.classList.remove("bg-surface-container-low", "text-on-surface");
        voiceOutputBtn.innerHTML = '<span class="material-symbols-outlined text-[14px]">volume_up</span><span>Speak On</span>';
        voiceOutputBtn.setAttribute("aria-pressed", "true");
    } else {
        voiceOutputBtn.classList.remove("bg-primary", "text-white", "shadow-[0_0_0_4px_rgba(73,85,179,0.15)]");
        voiceOutputBtn.classList.add("bg-surface-container-low", "text-on-surface");
        voiceOutputBtn.innerHTML = '<span class="material-symbols-outlined text-[14px]">volume_off</span><span>Speak Off</span>';
        voiceOutputBtn.setAttribute("aria-pressed", "false");
    }
}

function stopSpeechOutput() {
    if (window.speechSynthesis) {
        window.speechSynthesis.cancel();
    }
}

function speakAssistantResponse(text) {
    if (!state.voiceOutputEnabled || !window.speechSynthesis) return;
    const message = (text || "").trim();
    if (!message) return;

    stopSpeechOutput();

    try {
        window.speechSynthesis.resume();
    } catch {
        // Ignore browsers that do not expose resume() reliably.
    }

    const utterance = new SpeechSynthesisUtterance(message);
    utterance.lang = "en-US";
    utterance.rate = 1.0;
    utterance.pitch = 1.0;

    const voices = window.speechSynthesis.getVoices?.() || [];
    const voice = voices.find(v => (v.lang || "").toLowerCase().startsWith("en")) || voices[0];
    if (voice) {
        utterance.voice = voice;
    }

    window.speechSynthesis.speak(utterance);
}

/** Set button loading state */
function setBtnLoading(btn, loading, originalHtml = null) {
    if (loading) {
        btn._origHtml = btn.innerHTML;
        btn.disabled = true;
        btn.innerHTML = `<span class="flex items-center gap-2"><span class="spinner"></span></span>`;
    } else {
        btn.disabled = false;
        btn.innerHTML = originalHtml || btn._origHtml || "";
    }
}

function animateChatEntry(node) {
    if (!node) return;
    node.classList.add("glimmer-chat-enter");
    window.setTimeout(() => {
        node.classList.remove("glimmer-chat-enter");
    }, 520);
}

function initGlimmerReveals() {
    const revealNodes = document.querySelectorAll("[data-glimmer-reveal]");
    if (!revealNodes.length) return;

    const observer = new IntersectionObserver((entries) => {
        entries.forEach((entry) => {
            if (!entry.isIntersecting) return;
            entry.target.classList.add("is-visible");
            observer.unobserve(entry.target);
        });
    }, { threshold: 0.12 });

    revealNodes.forEach((node) => {
        if (!node.classList.contains("glimmer-reveal")) {
            node.classList.add("glimmer-reveal");
        }
        observer.observe(node);
    });
}


/* ─── View Navigation ─────────────────────────────────────────── */

function showView(id) {
    document.querySelectorAll(".view-section").forEach(el => {
        el.classList.remove("active");
    });
    const activeView = document.getElementById(id);
    activeView?.classList.add("active");

    if (activeView) {
        const stagedItems = activeView.querySelectorAll("[data-glimmer-reveal]");
        stagedItems.forEach((el) => {
            el.classList.remove("is-visible");
            window.setTimeout(() => el.classList.add("is-visible"), 40);
        });
    }
}

function setNavActive(navEl) {
    document.querySelectorAll("#view-session .nav-link").forEach(el => {
        el.classList.remove("bg-indigo-50", "text-primary", "shadow-[0_0_20px_rgba(11,26,125,0.1)]");
        el.classList.add("text-slate-400");
        el.querySelector(".material-symbols-outlined")?.classList.remove("icon-filled");
    });
    if (navEl) {
        navEl.classList.add("bg-indigo-50", "text-primary", "shadow-[0_0_20px_rgba(11,26,125,0.1)]");
        navEl.classList.remove("text-slate-400");
        navEl.querySelector(".material-symbols-outlined")?.classList.add("icon-filled");
    }
}

function setMobNavActive(target) {
    document.querySelectorAll(".mob-nav-link").forEach(el => {
        el.classList.remove("text-primary", "bg-primary/10");
        el.classList.add("text-slate-400");
        el.querySelector(".material-symbols-outlined")?.classList.remove("icon-filled");
    });
    const activeBtn = document.getElementById(`mob-nav-${target}`);
    if (activeBtn) {
        activeBtn.classList.add("text-primary", "bg-primary/10");
        activeBtn.classList.remove("text-slate-400");
        activeBtn.querySelector(".material-symbols-outlined")?.classList.add("icon-filled");
    }
}

/** Navigate to a section from anywhere (handles view switching + panels) */
function navigateTo(target) {
    closeAllPanels();

    if (target === "chat") {
        showView("view-session");
        setNavActive(navSession);
        setMobNavActive("chat");
    } else if (target === "study") {
        showView("view-study-lab");
        loadStudyLabData();
    } else if (target === "analytics") {
        showView("view-session");
        setNavActive(navAnalytics);
        setMobNavActive("analytics");
        openPanel(panelAnalytics);
        loadAnalytics();
    } else if (target === "archives") {
        showView("view-session");
        setNavActive(navArchives);
        openPanel(panelArchives);
        loadArchives();
    } else if (target === "settings") {
        showView("view-session");
        setNavActive(navSettings);
        openPanel(panelSettings);
        loadSettings();
    } else if (target === "more") {
        // Mobile "More" — open archives for now
        showView("view-session");
        setMobNavActive("more");
        openPanel(panelArchives);
        loadArchives();
    }
}


/* ─── Overlay Panels ──────────────────────────────────────────── */

function openPanel(panel) {
    if (!panel) return;
    closeAllPanels();
    panel.classList.add("open");
    backdrop?.classList.remove("hidden");
}

function closeAllPanels() {
    [panelAnalytics, panelArchives, panelSettings]
        .filter(Boolean)
        .forEach((p) => p.classList.remove("open"));
    backdrop?.classList.add("hidden");
}


/* ─── Welcome Screen ──────────────────────────────────────────── */

nameInput?.addEventListener("input", () => {
    const name = nameInput.value.trim();
    welcomeNameDisp.textContent = name || "learner.";
});

nameInput?.addEventListener("keydown", (e) => {
    if (e.key === "Enter") startSession();
});

topicInput?.addEventListener("keydown", (e) => {
    if (e.key === "Enter") startSession();
});

// Mode toggle
modeTextBtn?.addEventListener("click", () => {
    state.interactionMode = "text";
    modeTextBtn.classList.add("bg-white", "shadow-[0_4px_12px_rgba(11,26,125,0.05)]", "text-primary");
    modeTextBtn.classList.remove("text-on-surface-variant");
    modeVoiceBtn.classList.remove("bg-white", "shadow-[0_4px_12px_rgba(11,26,125,0.05)]", "text-primary");
    modeVoiceBtn.classList.add("text-on-surface-variant");
});

modeVoiceBtn?.addEventListener("click", () => {
    state.interactionMode = "voice";
    modeVoiceBtn.classList.add("bg-white", "shadow-[0_4px_12px_rgba(11,26,125,0.05)]", "text-primary");
    modeVoiceBtn.classList.remove("text-on-surface-variant");
    modeTextBtn.classList.remove("bg-white", "shadow-[0_4px_12px_rgba(11,26,125,0.05)]", "text-primary");
    modeTextBtn.classList.add("text-on-surface-variant");
});

voiceOutputBtn?.addEventListener("click", () => {
    state.voiceOutputEnabled = !state.voiceOutputEnabled;
    if (!state.voiceOutputEnabled) {
        stopSpeechOutput();
    }
    updateVoiceOutputButton();
});

updateVoiceOutputButton();


/* ─── Session Start ───────────────────────────────────────────── */

async function startSession() {
    const name = nameInput.value.trim();
    const topic = topicInput?.value?.trim() || "General";
    startBtn.disabled = true;

    // Show loading state
    startBtnContent?.classList.add("hidden");
    startBtnLoading?.classList.remove("hidden");
    startBtnLoading?.classList.add("flex");
    welcomeStatus.textContent = "Initializing FIA engine — this may take a moment…";
    welcomeStatus.classList.remove("text-error");

    try {
        const data = await api("/api/session/start", "POST", { name, topic });
        state.learner = data.learner;
        state.sessionStartTime = Date.now();

        // Update session header
        sessionLearner.textContent = data.learner.name;
        if (sessionThreadTitle) {
            sessionThreadTitle.textContent = data.thread?.title
                ? `Topic: ${data.thread.title}`
                : "";
        }
        if (studyThreadTitle) {
            studyThreadTitle.textContent = data.thread?.title || "";
        }

        // Set init time
        const now = new Date();
        const initTimeEl = document.getElementById("session-init-time");
        if (initTimeEl) {
            initTimeEl.textContent = `Session Initialized • ${now.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`;
        }

        // Switch to session view
        showView("view-session");
        setNavActive(navSession);

        // Add greeting
        appendFiaMessage(data.greeting, "greeting");
        speakAssistantResponse(data.greeting);

        // Start elapsed timer
        startElapsedTimer();

        // Start status polling
        refreshStatus();

        // Focus input
        messageInput.focus();

    } catch (err) {
        welcomeStatus.textContent = `Error: ${err.message}`;
        welcomeStatus.classList.add("text-error");
    } finally {
        startBtn.disabled = false;
        startBtnContent?.classList.remove("hidden");
        startBtnLoading?.classList.add("hidden");
        startBtnLoading?.classList.remove("flex");
    }
}

startBtn?.addEventListener("click", startSession);


/* ─── Chat Messages ───────────────────────────────────────────── */

function appendUserMessage(text) {
    const wrapper = document.createElement("div");
    wrapper.className = "flex flex-col items-end w-full max-w-3xl ml-auto";
    wrapper.innerHTML = `
        <div class="bg-surface-container-lowest px-6 md:px-8 py-5 md:py-6 rounded-[2rem] rounded-tr-lg shadow-[0_8px_32px_rgba(25,28,29,0.02)] max-w-[85%]">
            <p class="font-body text-base text-on-surface leading-relaxed">${escapeHtml(text)}</p>
        </div>
    `;
    chatLog.appendChild(wrapper);
    animateChatEntry(wrapper);
    chatLog.scrollTop = chatLog.scrollHeight;
}

function appendFiaMessage(text, meta = "", sources = []) {
    const wrapper = document.createElement("div");
    wrapper.className = "flex flex-col items-start w-full max-w-4xl mr-auto";

    const modelTag = state.activeModel && state.activeModel !== "none"
        ? `<span class="font-body text-[0.65rem] tracking-wider text-outline uppercase">[model: ${escapeHtml(state.activeModel)}]</span>`
        : "";

    const sourcesHtml = Array.isArray(sources) && sources.length > 0
        ? `
            <div class="mt-4 pt-3 border-t border-outline-variant/30">
                <p class="text-[10px] uppercase tracking-wider text-outline mb-2 flex items-center gap-1">
                    <span class="material-symbols-outlined text-[12px]">link</span>
                    Grounded Sources
                </p>
                <div class="space-y-2">
                    ${sources.slice(0, 3).map((s) => `
                        <div class="text-xs text-on-surface-variant bg-surface-container-low rounded-md px-3 py-2">
                            <div class="font-semibold text-on-surface">${escapeHtml(s.filename || "document")}</div>
                            <div class="mt-1">${escapeHtml((s.snippet || "").slice(0, 140))}…</div>
                        </div>
                    `).join("")}
                </div>
            </div>
        `
        : "";

    wrapper.innerHTML = `
        <div class="flex items-center gap-3 mb-3 ml-2">
            <div class="w-8 h-8 rounded-full bg-primary/10 flex items-center justify-center">
                <span class="font-headline italic text-sm text-primary">F</span>
            </div>
            <span class="font-body text-xs font-medium text-on-surface-variant tracking-wide">FIA</span>
            ${modelTag}
        </div>
        <div class="bg-surface-variant/40 backdrop-blur-[20px] px-6 md:px-10 py-6 md:py-8 rounded-[2rem] rounded-tl-lg shadow-[0_16px_48px_rgba(11,26,125,0.03)]">
            <div class="font-body text-base leading-[1.8] text-on-surface">${escapeHtml(text)}</div>
            ${sourcesHtml}
        </div>
        ${meta ? `<span class="text-[0.6rem] text-outline mt-2 ml-4 tracking-wider uppercase">${escapeHtml(meta)}</span>` : ""}
    `;
    chatLog.appendChild(wrapper);
    animateChatEntry(wrapper);
    chatLog.scrollTop = chatLog.scrollHeight;
}

function appendThinkingIndicator() {
    const wrapper = document.createElement("div");
    wrapper.id = "thinking-indicator";
    wrapper.className = "flex flex-col items-start w-full max-w-4xl mr-auto";
    wrapper.innerHTML = `
        <div class="flex items-center gap-3 mb-3 ml-2">
            <div class="w-8 h-8 rounded-full bg-primary/10 flex items-center justify-center">
                <span class="font-headline italic text-sm text-primary">F</span>
            </div>
            <span class="font-body text-xs font-medium text-on-surface-variant tracking-wide">FIA</span>
        </div>
        <div class="bg-surface-variant/40 backdrop-blur-[20px] px-10 py-6 rounded-[2rem] rounded-tl-lg shadow-[0_16px_48px_rgba(11,26,125,0.03)] flex items-center gap-2">
            <div class="thinking-dot w-2 h-2 rounded-full bg-primary/60"></div>
            <div class="thinking-dot w-2 h-2 rounded-full bg-primary/60"></div>
            <div class="thinking-dot w-2 h-2 rounded-full bg-primary/60"></div>
        </div>
    `;
    chatLog.appendChild(wrapper);
    animateChatEntry(wrapper);
    chatLog.scrollTop = chatLog.scrollHeight;
}

function removeThinkingIndicator() {
    const el = document.getElementById("thinking-indicator");
    if (el) el.remove();
}

function detectSpeechRecognition() {
    return window.SpeechRecognition || window.webkitSpeechRecognition || null;
}

async function captureBrowserTranscript(timeoutMs = 12000) {
    const Recognition = detectSpeechRecognition();
    if (!Recognition) {
        throw new Error("Browser speech recognition is not available.");
    }

    return new Promise((resolve, reject) => {
        const recognition = new Recognition();
        let settled = false;

        recognition.lang = "en-US";
        recognition.interimResults = false;
        recognition.maxAlternatives = 1;

        const timer = setTimeout(() => {
            if (settled) return;
            settled = true;
            try { recognition.stop(); } catch (_) {}
            reject(new Error("Voice capture timed out. Please try again."));
        }, timeoutMs);

        recognition.onresult = (event) => {
            if (settled) return;
            const transcript = event?.results?.[0]?.[0]?.transcript?.trim() || "";
            if (!transcript) return;
            settled = true;
            clearTimeout(timer);
            resolve(transcript);
        };

        recognition.onerror = (event) => {
            if (settled) return;
            settled = true;
            clearTimeout(timer);
            const reason = event?.error ? String(event.error) : "unknown";
            reject(new Error(`Voice recognition failed: ${reason}`));
        };

        recognition.onend = () => {
            if (settled) return;
            settled = true;
            clearTimeout(timer);
            reject(new Error("No speech detected."));
        };

        try {
            recognition.start();
        } catch (err) {
            clearTimeout(timer);
            reject(new Error((err && err.message) || "Unable to start voice recognition."));
        }
    });
}


/* ─── Send Message ────────────────────────────────────────────── */

async function sendMessage() {
    const message = messageInput.value.trim();
    if (!message) return;

    messageInput.value = "";
    messageInput.style.height = "auto";
    appendUserMessage(message);
    appendThinkingIndicator();

    sendBtn.disabled = true;

    try {
        const data = await api("/api/chat", "POST", { message });

        removeThinkingIndicator();

        state.activeModel = data.model || state.activeModel;
        const turnInfo = `turn ${data.turn || 0}`;
        appendFiaMessage(data.response, turnInfo, data.sources || []);
        speakAssistantResponse(data.response);

        if (data.sessionEnded) {
            appendFiaMessage(data.summary || "Session ended.", "session summary");
            speakAssistantResponse(data.summary || "Session ended.");
            disableChat();
        }
    } catch (err) {
        removeThinkingIndicator();
        appendFiaMessage(`I encountered an error: ${err.message}`, "error");
    } finally {
        sendBtn.disabled = false;
        refreshStatus();
    }
}

sendBtn?.addEventListener("click", sendMessage);

messageInput?.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
    }
});


/* ─── Voice Turn ──────────────────────────────────────────────── */

async function captureVoiceTurn() {
    voiceBtn.disabled = true;
    sendBtn.disabled = true;
    voiceBtn.classList.add("pulse-ring", "bg-primary/10");

    appendThinkingIndicator();

    try {
        let data;

        const Recognition = detectSpeechRecognition();
        if (Recognition) {
            const transcript = await captureBrowserTranscript(15000);
            if (!transcript) {
                throw new Error("No speech detected.");
            }
            appendUserMessage(transcript);
            data = await api("/api/chat", "POST", { message: transcript });
            data = {
                ...data,
                transcript,
            };
        } else {
            // Fallback for environments without Web Speech API.
            data = await api("/api/voice/turn", "POST", { timeout: 15 });
        }

        removeThinkingIndicator();
        state.voiceAvailable = true;

        // Show what was transcribed
        if (data.transcript) {
            appendUserMessage(data.transcript);
        }

        state.activeModel = data.model || state.activeModel;
        const turnInfo = `voice • turn ${data.turn || 0}`;
        appendFiaMessage(data.response, turnInfo, data.sources || []);
        speakAssistantResponse(data.response);

        if (data.sessionEnded) {
            appendFiaMessage(data.summary || "Session ended.", "session summary");
            speakAssistantResponse(data.summary || "Session ended.");
            disableChat();
        }
    } catch (err) {
        removeThinkingIndicator();
        const errMsg = err.message || "";
        if (errMsg.includes("Voice") || errMsg.includes("microphone") || errMsg.includes("not found")) {
            appendFiaMessage("Voice mode isn't available right now. Please use text input instead.", "system");
            state.voiceAvailable = false;
        } else {
            appendFiaMessage(`Voice error: ${err.message}`, "error");
        }
    } finally {
        voiceBtn.disabled = false;
        sendBtn.disabled = false;
        voiceBtn.classList.remove("pulse-ring", "bg-primary/10");
        refreshStatus();
    }
}

voiceBtn?.addEventListener("click", captureVoiceTurn);


/* ─── End Session ─────────────────────────────────────────────── */

async function endSession() {
    try {
        stopSpeechOutput();
        const data = await api("/api/session/end", "POST", {});
        if (data.summary) {
            // If we're on study lab, switch to chat first
            if (viewStudyLab.classList.contains("active")) {
                showView("view-session");
            }
            appendFiaMessage(data.summary, "session summary");
        }
        disableChat();

        // After a brief delay, return to welcome
        setTimeout(() => {
            stopElapsedTimer();
            resetChatLog();
            showView("view-welcome");
            welcomeStatus.textContent = "Session ended. Ready for a new one.";
        }, 2000);
    } catch (err) {
        appendFiaMessage(`Error ending session: ${err.message}`, "error");
    }
}

endSessionBtn?.addEventListener("click", endSession);

// Also wire the end-session button in the study lab nav
document.querySelectorAll(".study-end-session-btn").forEach(btn => {
    btn.addEventListener("click", endSession);
});

function disableChat() {
    sendBtn.disabled = true;
    messageInput.disabled = true;
    voiceBtn.disabled = true;
    messageInput.placeholder = "Session ended";
}

function resetChatLog() {
    // Rebuild the chat area
    chatLog.innerHTML = `
        <div class="flex justify-center mt-8 mb-4">
            <div class="bg-surface-container-low/50 backdrop-blur-sm px-6 py-2 rounded-full flex items-center gap-3">
                <span class="material-symbols-outlined text-[1rem] text-primary">schedule</span>
                <span id="session-init-time" class="font-body text-xs tracking-widest text-on-surface-variant uppercase">Session Initialized</span>
            </div>
        </div>
    `;
    sendBtn.disabled = false;
    messageInput.disabled = false;
    voiceBtn.disabled = false;
    messageInput.placeholder = "Shape your thoughts...";

    // Clear study lab output
    if (studyToolsOutput) studyToolsOutput.innerHTML = "";
    if (studyToolsStatus) studyToolsStatus.textContent = "";
    state.currentQuizData = null;
}


/* ─── Elapsed Timer ───────────────────────────────────────────── */

function startElapsedTimer() {
    stopElapsedTimer();
    state.elapsedTimer = setInterval(() => {
        if (!state.sessionStartTime) return;
        const elapsed = (Date.now() - state.sessionStartTime) / 1000;
        statusElapsed.textContent = formatTime(elapsed);
    }, 1000);
}

function stopElapsedTimer() {
    if (state.elapsedTimer) {
        clearInterval(state.elapsedTimer);
        state.elapsedTimer = null;
    }
}


/* ─── Status Refresh ──────────────────────────────────────────── */

async function refreshStatus() {
    // Only poll when a session is active
    if (!viewSession.classList.contains("active") && !viewStudyLab.classList.contains("active")) return;

    try {
        const data = await api("/api/status");
        state.activeModel = data.activeModel || "none";

        // Connection
        const isOnline = data.online;
        statusOnline.textContent = isOnline ? "Online" : "Offline";
        statusDot.className = isOnline
            ? "w-1.5 h-1.5 rounded-full bg-emerald-500 shadow-[0_0_8px_rgba(16,185,129,0.5)]"
            : "w-1.5 h-1.5 rounded-full bg-amber-500 shadow-[0_0_8px_rgba(245,158,11,0.5)]";

        // Also update welcome screen connection indicator
        welcomeConn.textContent = isOnline
            ? "Online — Gemini"
            : "Offline — Phi-3";

        // Model
        statusModel.textContent = state.activeModel !== "none" ? state.activeModel : "—";

        // Turn
        statusTurn.textContent = `Turn ${data.turnCount || 0}`;

        // VRAM
        if (data.vramUsedMb != null) {
            statusVram.textContent = `VRAM ${Math.round(data.vramUsedMb)} MB`;
        } else {
            statusVram.textContent = "";
        }

    } catch (_) {
        statusOnline.textContent = "Unknown";
        welcomeConn.textContent = "Unknown";
    }
}

async function showSystemStatus(target = "welcome") {
    try {
        const data = await api("/api/status");
        const onlineText = data.online ? "Online" : "Offline";
        const modelText = data.activeModel && data.activeModel !== "none"
            ? data.activeModel
            : "waiting";
        const statusLine = `Status: ${onlineText} | Model: ${modelText} | Turn: ${data.turnCount || 0}`;

        if (target === "welcome") {
            welcomeStatus.textContent = statusLine;
            welcomeStatus.classList.remove("text-error");
        } else {
            appendFiaMessage(statusLine, "system status");
        }
    } catch (err) {
        if (target === "welcome") {
            welcomeStatus.textContent = `Status error: ${err.message}`;
            welcomeStatus.classList.add("text-error");
        } else {
            appendFiaMessage(`Status error: ${err.message}`, "system status");
        }
    }
}

// Poll status every 5 seconds (the function itself checks if session is active)
setInterval(refreshStatus, 5000);


/* ─── Analytics Panel ─────────────────────────────────────────── */

async function loadAnalytics() {
    try {
        const data = await api("/api/analytics");

        // Metrics
        metricSessions.textContent = String(data.totals?.sessions || 0);
        metricTurns.textContent = String(data.totals?.turns || 0);

        // Model usage
        if (data.modelUsage && data.modelUsage.length > 0) {
            metricModels.innerHTML = data.modelUsage
                .map(m => `<div class="flex justify-between"><span>${escapeHtml(m.model)}</span><span class="text-primary font-medium">${m.count}</span></div>`)
                .join("");
        } else {
            metricModels.textContent = "—";
        }

        if (data.quiz && Number(data.quiz.attempts || 0) > 0) {
            metricModels.innerHTML += `
                <div class="border-t border-outline-variant/30 mt-2 pt-2">
                    <div class="flex justify-between"><span>Quiz Attempts</span><span class="text-primary font-medium">${data.quiz.attempts}</span></div>
                    <div class="flex justify-between"><span>Avg Score</span><span class="text-primary font-medium">${Math.round(data.quiz.avgScore || 0)}%</span></div>
                </div>
            `;
        }

        // Topic confidence bars
        if (data.topics && data.topics.length > 0) {
            topicsBars.innerHTML = data.topics.map(t => {
                const pct = Math.round((t.confidence || 0) * 100);
                return `
                    <div class="flex flex-col gap-2">
                        <div class="flex justify-between items-center">
                            <span class="font-body text-sm font-semibold text-on-surface">${escapeHtml(t.topic)}</span>
                            <span class="font-body text-xs text-primary font-bold">${pct}%</span>
                        </div>
                        <div class="w-full h-1 bg-surface-container rounded-full overflow-hidden">
                            <div class="h-full bg-primary rounded-full transition-all duration-500" style="width: ${pct}%"></div>
                        </div>
                    </div>
                `;
            }).join("");
        } else {
            topicsBars.innerHTML = `<p class="font-body text-sm text-on-surface-variant">No topics tracked yet.</p>`;
        }

        // Strong areas
        if (data.strongAreas && data.strongAreas.length > 0) {
            strongList.innerHTML = data.strongAreas
                .map(a => `<li class="flex items-center gap-2"><span class="w-1.5 h-1.5 rounded-full bg-primary"></span>${escapeHtml(a)}</li>`)
                .join("");
        } else {
            strongList.innerHTML = `<li class="text-on-surface-variant">None yet</li>`;
        }

        // Weak areas
        if (data.weakAreas && data.weakAreas.length > 0) {
            weakList.innerHTML = data.weakAreas
                .map(a => `<li class="flex items-center gap-2"><span class="w-1.5 h-1.5 rounded-full bg-secondary"></span>${escapeHtml(a)}</li>`)
                .join("");
        } else {
            weakList.innerHTML = `<li class="text-on-surface-variant">None yet</li>`;
        }

    } catch (err) {
        topicsBars.innerHTML = `<p class="font-body text-sm text-error">Error loading analytics: ${err.message}</p>`;
    }
}


/* ─── Archives Panel ──────────────────────────────────────────── */

async function loadArchives() {
    try {
        const data = await api("/api/history?limit=20");
        const items = data.items || [];

        if (items.length === 0) {
            archivesList.innerHTML = `
                <div class="absolute left-3 top-0 bottom-0 w-[1px] bg-outline-variant/30 z-0 hidden md:block"></div>
                <p class="font-body text-on-surface-variant text-sm pl-10">No sessions yet.</p>
            `;
            return;
        }

        archivesList.innerHTML = `<div class="absolute left-3 top-0 bottom-0 w-[1px] bg-outline-variant/30 z-0 hidden md:block"></div>` +
            items.map((item, i) => {
                const topics = (item.topics || []).join(", ") || "General";
                const duration = item.endedAt && item.startedAt
                    ? Math.round((new Date(item.endedAt) - new Date(item.startedAt)) / 60000)
                    : "—";
                const durationStr = typeof duration === "number" ? `${duration} MIN` : duration;

                return `
                    <div class="flex flex-col md:flex-row gap-4 items-start relative z-10 group ${i > 0 ? "mt-4" : ""}">
                        <div class="md:w-28 flex-shrink-0 pt-1 text-right pr-4 relative">
                            <div class="hidden md:block absolute -right-[4px] top-3 w-2 h-2 rounded-full bg-surface-container-highest group-hover:bg-primary transition-colors duration-500"></div>
                            <div class="font-body text-sm font-medium text-on-surface">${formatDate(item.startedAt)}</div>
                            <div class="font-body text-xs text-on-surface-variant tracking-wider mt-1">${durationStr}</div>
                        </div>
                        <div class="bg-surface-container-low rounded-xl p-5 md:p-6 w-full hover:shadow-[0_20px_40px_rgba(11,26,125,0.03)] transition-all duration-500">
                            <div class="flex justify-between items-start mb-3">
                                <h2 class="font-headline text-xl text-on-surface leading-tight group-hover:text-primary transition-colors duration-300">${escapeHtml(topics)}</h2>
                                <span class="font-body text-xs text-on-surface-variant">${item.turns || 0} turns</span>
                            </div>
                            <p class="font-body text-sm text-on-surface-variant leading-relaxed">${escapeHtml(item.summary || "No summary captured.")}</p>
                            <div class="mt-4">
                                <button class="px-4 py-2 rounded-full text-xs font-semibold bg-primary/10 text-primary hover:bg-primary/20 transition-colors" onclick="toggleArchiveTranscript(${item.id}, this)">
                                    View Discussion
                                </button>
                            </div>
                            <div id="archive-transcript-${item.id}" class="mt-4 hidden rounded-xl bg-white/70 border border-outline-variant/40 p-4 space-y-3"></div>
                        </div>
                    </div>
                `;
            }).join("");

    } catch (err) {
        archivesList.innerHTML = `<p class="font-body text-sm text-error">Error loading archives: ${err.message}</p>`;
    }
}

async function toggleArchiveTranscript(sessionId, triggerEl) {
    const container = document.getElementById(`archive-transcript-${sessionId}`);
    if (!container) return;

    const isOpen = !container.classList.contains("hidden");
    if (isOpen) {
        container.classList.add("hidden");
        triggerEl.textContent = "View Discussion";
        return;
    }

    if (!state.archiveTranscripts[sessionId]) {
        container.innerHTML = `<p class="text-sm text-on-surface-variant">Loading discussion…</p>`;
        try {
            const data = await api(`/api/history/${sessionId}/interactions`);
            state.archiveTranscripts[sessionId] = data.items || [];
        } catch (err) {
            container.innerHTML = `<p class="text-sm text-error">Failed to load discussion: ${escapeHtml(err.message)}</p>`;
            container.classList.remove("hidden");
            triggerEl.textContent = "Hide Discussion";
            return;
        }
    }

    const rows = state.archiveTranscripts[sessionId];
    if (!rows.length) {
        container.innerHTML = `<p class="text-sm text-on-surface-variant">No transcript entries for this session.</p>`;
    } else {
        container.innerHTML = rows.map((row) => {
            const isUser = row.role === "user";
            const roleLabel = isUser ? "You" : "FIA";
            const roleClass = isUser
                ? "bg-surface-container-low text-on-surface"
                : "bg-surface-variant/50 text-on-surface";
            const meta = !isUser && row.model
                ? `<div class="text-[10px] tracking-wider uppercase text-outline mt-1">${escapeHtml(row.model)} ${row.strategy ? `• ${escapeHtml(row.strategy)}` : ""}</div>`
                : "";
            const ts = row.timestamp ? `<span class="text-[10px] text-outline">${escapeHtml(formatTimestamp(row.timestamp))}</span>` : "";
            return `
                <div class="${roleClass} rounded-lg p-3">
                    <div class="flex items-center justify-between">
                        <span class="text-xs font-semibold uppercase tracking-wide">${roleLabel}</span>
                        ${ts}
                    </div>
                    <p class="text-sm mt-2 leading-relaxed">${escapeHtml(row.text || "")}</p>
                    ${meta}
                </div>
            `;
        }).join("");
    }

    container.classList.remove("hidden");
    triggerEl.textContent = "Hide Discussion";
}

window.toggleArchiveTranscript = toggleArchiveTranscript;


/* ─── Settings Panel ──────────────────────────────────────────── */

async function loadSettings() {
    try {
        const data = await api("/api/settings");
        settingVad.value = data.VAD_THRESHOLD ?? "";
        settingMaxSentences.value = data.MAX_RESPONSE_SENTENCES ?? "";
        settingWhisperSize.value = data.WHISPER_MODEL_SIZE ?? "small";
        settingGpuLayers.value = data.PHI3_N_GPU_LAYERS ?? -1;
    } catch (_) {}
}

async function saveSettings() {
    saveSettingsBtn.disabled = true;
    settingsStatus.textContent = "Saving…";
    try {
        const payload = {
            VAD_THRESHOLD: Number(settingVad.value),
            MAX_RESPONSE_SENTENCES: Number(settingMaxSentences.value),
            WHISPER_MODEL_SIZE: settingWhisperSize.value,
            PHI3_N_GPU_LAYERS: Number(settingGpuLayers.value),
        };
        await api("/api/settings", "PUT", payload);
        settingsStatus.textContent = "Settings saved. Some changes apply on next initialization.";
    } catch (err) {
        settingsStatus.textContent = `Error: ${err.message}`;
    } finally {
        saveSettingsBtn.disabled = false;
    }
}

saveSettingsBtn?.addEventListener("click", saveSettings);


/* ═══════════════════════════════════════════════════════════════════
   STUDY LAB — Full Page View
   ═══════════════════════════════════════════════════════════════════ */

/** Load all study lab data */
async function loadStudyLabData() {
    if (studyToolsStatus) {
        studyToolsStatus.textContent = "Study Lab uses your current topic and session discussion only.";
    }
}


/* ─── Quiz Generation (Rich Full-Page) ────────────────────────── */

async function generateQuiz() {
    if (!studyToolsOutput) return;
    studyToolsStatus.textContent = "";
    setBtnLoading(studyQuizBtn, true);

    try {
        const data = await api("/api/study/quiz?count=5");
        const questions = data.questions || [];
        state.currentQuizData = questions;

        if (!questions.length) {
            studyToolsOutput.innerHTML = `
                <div class="bg-surface-container-lowest rounded-2xl p-8 text-center">
                    <span class="material-symbols-outlined text-4xl text-on-surface-variant/40 mb-3">quiz</span>
                    <p class="text-on-surface-variant">No quiz questions available yet. Start a session and talk through a topic first.</p>
                </div>`;
            return;
        }

        studyToolsOutput.innerHTML = `
            <div class="bg-surface-container-lowest rounded-2xl p-6 md:p-8 shadow-[0_20px_40px_rgba(11,26,125,0.02)]">
                <div class="flex items-center gap-3 mb-6">
                    <span class="material-symbols-outlined text-primary text-2xl">quiz</span>
                    <div>
                        <h2 class="font-headline text-xl text-on-surface">Quiz: ${escapeHtml(data.topic || "Current Topic")}</h2>
                        <p class="text-xs text-on-surface-variant">${questions.length} questions • Select the best answer</p>
                    </div>
                </div>
                <form id="study-quiz-form" class="space-y-6">
                    ${questions.map((q, idx) => `
                        <div class="quiz-question rounded-xl bg-white/80 border border-outline-variant/30 p-5 md:p-6 transition-all" data-idx="${idx}">
                            <div class="flex items-start gap-3 mb-4">
                                <span class="w-8 h-8 rounded-full bg-primary/10 flex items-center justify-center text-primary font-bold text-sm flex-shrink-0">${idx + 1}</span>
                                <p class="font-medium text-on-surface leading-relaxed">${escapeHtml(q.question || "")}</p>
                            </div>
                            <div class="space-y-2 ml-11">
                                ${(q.options || []).map((opt, j) => `
                                    <label class="quiz-option flex items-center gap-3 p-3 rounded-lg border border-outline-variant/20 cursor-pointer hover:border-primary/40 hover:bg-primary/[0.02] transition-all" data-q="${idx}" data-opt="${j}">
                                        <input type="radio" name="q_${idx}" value="${j}" class="accent-primary w-4 h-4" />
                                        <span class="text-sm text-on-surface">${escapeHtml(opt)}</span>
                                    </label>
                                `).join("")}
                            </div>
                        </div>
                    `).join("")}
                    <button type="submit" id="quiz-submit-btn" class="group relative px-8 py-4 bg-primary text-white rounded-full font-body text-sm overflow-hidden shadow-[0_12px_24px_rgba(11,26,125,0.12)] transition-transform hover:-translate-y-0.5">
                        <div class="absolute inset-0 bg-gradient-to-r from-primary to-primary-container opacity-0 group-hover:opacity-100 transition-opacity duration-500"></div>
                        <span class="relative z-10 flex items-center gap-3">
                            <span class="material-symbols-outlined text-[1rem]">check_circle</span>
                            Submit Quiz
                        </span>
                    </button>
                </form>
                <div id="quiz-result" class="hidden mt-6"></div>
            </div>
        `;

        // Wire form submission
        const form = document.getElementById("study-quiz-form");
        form?.addEventListener("submit", async (e) => {
            e.preventDefault();
            const answers = questions.map((_, idx) => {
                const selected = form.querySelector(`input[name="q_${idx}"]:checked`);
                return selected ? Number(selected.value) : -1;
            });
            await submitQuiz(questions, answers);
        });

        // Smooth scroll to output
        studyToolsOutput.scrollIntoView({ behavior: "smooth", block: "start" });

    } catch (err) {
        studyToolsStatus.innerHTML = `<span class="text-error">Quiz error: ${escapeHtml(err.message)}</span>`;
    } finally {
        setBtnLoading(studyQuizBtn, false, `
            <span class="material-symbols-outlined text-3xl">quiz</span>
            <span class="font-body text-sm font-semibold">Generate Quiz</span>
            <span class="font-body text-xs opacity-70">Multiple choice questions</span>
        `);
    }
}

async function submitQuiz(questions, answers) {
    const submitBtn = document.getElementById("quiz-submit-btn");
    if (submitBtn) setBtnLoading(submitBtn, true);

    try {
        const result = await api("/api/study/quiz/submit", "POST", { questions, answers });

        // Show answer feedback on each question
        questions.forEach((q, idx) => {
            const questionEl = document.querySelector(`.quiz-question[data-idx="${idx}"]`);
            if (!questionEl) return;

            const correctIdx = q.answerIndex;
            const userAnswer = answers[idx];

            questionEl.querySelectorAll(".quiz-option").forEach(opt => {
                const optIdx = parseInt(opt.dataset.opt);
                if (optIdx === correctIdx) {
                    opt.classList.add("quiz-correct");
                    opt.innerHTML += `<span class="material-symbols-outlined text-success text-[16px] ml-auto">check_circle</span>`;
                } else if (optIdx === userAnswer && userAnswer !== correctIdx) {
                    opt.classList.add("quiz-wrong");
                    opt.innerHTML += `<span class="material-symbols-outlined text-error text-[16px] ml-auto">cancel</span>`;
                }
                // Disable further interaction
                const radio = opt.querySelector("input[type=radio]");
                if (radio) radio.disabled = true;
                opt.style.pointerEvents = "none";
            });
        });

        // Show result banner
        const resultEl = document.getElementById("quiz-result");
        const pct = result.percent || 0;
        const color = pct >= 70 ? "text-success" : pct >= 40 ? "text-amber-600" : "text-error";
        const emoji = pct >= 70 ? "🎉" : pct >= 40 ? "📚" : "💪";
        if (resultEl) {
            resultEl.classList.remove("hidden");
            resultEl.innerHTML = `
                <div class="bg-surface-container-low rounded-xl p-6 text-center">
                    <p class="text-3xl mb-2">${emoji}</p>
                    <p class="font-headline text-2xl ${color} font-semibold">${result.score}/${result.total} — ${result.percent}%</p>
                    <p class="text-sm text-on-surface-variant mt-2">${
                        pct >= 70 ? "Excellent work! You've got a strong grasp of this material." :
                        pct >= 40 ? "Good effort! Review the highlighted answers to strengthen your understanding." :
                        "Keep studying! Revisit the topic with FIA and review the content again."
                    }</p>
                </div>
            `;
        }

        // Hide submit button
        if (submitBtn) submitBtn.style.display = "none";

    } catch (err) {
        studyToolsStatus.innerHTML = `<span class="text-error">Submit error: ${escapeHtml(err.message)}</span>`;
    }
}


/* ─── Flashcard Generation (Interactive Flip Cards) ───────────── */

async function generateFlashcards() {
    if (!studyToolsOutput) return;
    studyToolsStatus.textContent = "";
    setBtnLoading(studyFlashcardsBtn, true);

    try {
        const data = await api("/api/study/flashcards?count=8");
        const cards = data.cards || [];

        studyToolsOutput.innerHTML = `
            <div class="bg-surface-container-lowest rounded-2xl p-6 md:p-8 shadow-[0_20px_40px_rgba(11,26,125,0.02)]">
                <div class="flex items-center gap-3 mb-6">
                    <span class="material-symbols-outlined text-primary text-2xl">style</span>
                    <div>
                        <h2 class="font-headline text-xl text-on-surface">Flashcards: ${escapeHtml(data.topic || "Current Topic")}</h2>
                        <p class="text-xs text-on-surface-variant">${cards.length} cards • Click to flip</p>
                    </div>
                </div>
                <div class="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    ${cards.map((c, i) => `
                        <div class="flashcard" onclick="this.classList.toggle('flipped')">
                            <div class="flashcard-inner min-h-[180px]">
                                <div class="flashcard-front bg-white border border-outline-variant/30 rounded-xl p-6 flex flex-col justify-between h-full">
                                    <div>
                                        <div class="flex items-center justify-between mb-3">
                                            <span class="text-[10px] uppercase tracking-wider text-outline font-semibold">Card ${i + 1}</span>
                                            <span class="material-symbols-outlined text-primary/30 text-[16px]">flip</span>
                                        </div>
                                        <p class="font-medium text-on-surface leading-relaxed">${escapeHtml(c.question || "")}</p>
                                    </div>
                                    <p class="text-[10px] text-outline mt-4 uppercase tracking-wider">Tap to reveal answer</p>
                                </div>
                                <div class="flashcard-back bg-primary/5 border border-primary/20 rounded-xl p-6 flex flex-col justify-between">
                                    <div>
                                        <div class="flex items-center justify-between mb-3">
                                            <span class="text-[10px] uppercase tracking-wider text-primary font-semibold">Answer</span>
                                            <span class="material-symbols-outlined text-primary/40 text-[16px]">flip</span>
                                        </div>
                                        <p class="text-sm text-on-surface leading-relaxed">${escapeHtml(c.answer || "")}</p>
                                    </div>
                                    <p class="text-[10px] text-primary/60 mt-4 uppercase tracking-wider">Tap to flip back</p>
                                </div>
                            </div>
                        </div>
                    `).join("")}
                </div>
            </div>
        `;

        studyToolsOutput.scrollIntoView({ behavior: "smooth", block: "start" });

    } catch (err) {
        studyToolsStatus.innerHTML = `<span class="text-error">Flashcard error: ${escapeHtml(err.message)}</span>`;
    } finally {
        setBtnLoading(studyFlashcardsBtn, false, `
            <span class="material-symbols-outlined text-3xl text-primary">style</span>
            <span class="font-body text-sm font-semibold">Flashcards</span>
            <span class="font-body text-xs text-on-surface-variant">Interactive flip cards</span>
        `);
    }
}


/* ─── Revision Sheet Generation ───────────────────────────────── */

async function generateRevisionSheet() {
    if (!studyToolsOutput) return;
    studyToolsStatus.textContent = "";
    setBtnLoading(studyRevisionBtn, true);

    try {
        const data = await api("/api/study/revision-sheet");
        const terms = (data.keyTerms || []).map(t =>
            `<span class="px-3 py-1.5 rounded-full bg-primary/10 text-primary text-xs font-semibold">${escapeHtml(t)}</span>`
        ).join(" ");
        const summary = (data.summaryPoints || []).map(p =>
            `<li class="flex items-start gap-2"><span class="w-1.5 h-1.5 rounded-full bg-primary mt-2 flex-shrink-0"></span><span>${escapeHtml(p)}</span></li>`
        ).join("");
        const plan = (data.actionPlan || []).map(p =>
            `<li class="flex items-start gap-2"><span class="material-symbols-outlined text-[14px] text-primary mt-0.5 flex-shrink-0">check</span><span>${escapeHtml(p)}</span></li>`
        ).join("");

        studyToolsOutput.innerHTML = `
            <div class="bg-surface-container-lowest rounded-2xl p-6 md:p-8 shadow-[0_20px_40px_rgba(11,26,125,0.02)]">
                <div class="flex items-center gap-3 mb-6">
                    <span class="material-symbols-outlined text-primary text-2xl">summarize</span>
                    <div>
                        <h2 class="font-headline text-xl text-on-surface">${escapeHtml(data.title || "Revision Sheet")}</h2>
                        <p class="text-xs text-on-surface-variant">Auto-generated from your materials and sessions</p>
                    </div>
                </div>

                <!-- Key Terms -->
                <div class="mb-6">
                    <h3 class="font-body text-xs uppercase tracking-wider text-on-surface-variant mb-3 flex items-center gap-2">
                        <span class="material-symbols-outlined text-[14px]">label</span>
                        Key Terms
                    </h3>
                    <div class="flex flex-wrap gap-2">${terms || "<span class='text-xs text-on-surface-variant italic'>No key terms yet.</span>"}</div>
                </div>

                <div class="grid md:grid-cols-2 gap-6">
                    <!-- Summary -->
                    <div class="bg-surface-container-low rounded-xl p-5">
                        <h3 class="font-body text-xs uppercase tracking-wider text-on-surface-variant mb-3 flex items-center gap-2">
                            <span class="material-symbols-outlined text-[14px]">description</span>
                            Summary Points
                        </h3>
                        <ul class="space-y-3 text-sm text-on-surface leading-relaxed">${summary}</ul>
                    </div>
                    <!-- Action Plan -->
                    <div class="bg-primary/[0.03] rounded-xl p-5">
                        <h3 class="font-body text-xs uppercase tracking-wider text-primary mb-3 flex items-center gap-2">
                            <span class="material-symbols-outlined text-[14px]">task_alt</span>
                            Action Plan
                        </h3>
                        <ul class="space-y-3 text-sm text-on-surface leading-relaxed">${plan}</ul>
                    </div>
                </div>
            </div>
        `;

        studyToolsOutput.scrollIntoView({ behavior: "smooth", block: "start" });

    } catch (err) {
        studyToolsStatus.innerHTML = `<span class="text-error">Revision error: ${escapeHtml(err.message)}</span>`;
    } finally {
        setBtnLoading(studyRevisionBtn, false, `
            <span class="material-symbols-outlined text-3xl text-primary">summarize</span>
            <span class="font-body text-sm font-semibold">Revision Sheet</span>
            <span class="font-body text-xs text-on-surface-variant">Key terms & summary</span>
        `);
    }
}

// Wire study tool buttons
studyQuizBtn?.addEventListener("click", generateQuiz);
studyFlashcardsBtn?.addEventListener("click", generateFlashcards);
studyRevisionBtn?.addEventListener("click", generateRevisionSheet);


/* ─── Nav Event Wiring ────────────────────────────────────────── */

// Session view side nav
navSession?.addEventListener("click", () => navigateTo("chat"));
navStudy?.addEventListener("click", () => navigateTo("study"));
navAnalytics?.addEventListener("click", () => navigateTo("analytics"));
navArchives?.addEventListener("click", () => navigateTo("archives"));
navSettings?.addEventListener("click", () => navigateTo("settings"));

// Study Lab side nav (mirrors session nav)
document.querySelectorAll(".nav-link-study").forEach(el => {
    el.addEventListener("click", () => navigateTo(el.dataset.target));
});

// Mobile nav for study lab
document.querySelectorAll(".mob-nav-link-study").forEach(el => {
    el.addEventListener("click", () => navigateTo(el.dataset.target));
});

// Header buttons
quickStudyBtn?.addEventListener("click", () => navigateTo("study"));

// Study Lab back button
studyBackBtn?.addEventListener("click", () => navigateTo("chat"));

// Mobile nav (session view)
mobNavChat?.addEventListener("click", () => navigateTo("chat"));
mobNavStudy?.addEventListener("click", () => navigateTo("study"));
mobNavAnalytics?.addEventListener("click", () => navigateTo("analytics"));
mobNavMore?.addEventListener("click", () => navigateTo("more"));

// Panel close buttons
closeAnalytics?.addEventListener("click", () => {
    closeAllPanels();
    setNavActive(navSession);
    setMobNavActive("chat");
});

closeArchives?.addEventListener("click", () => {
    closeAllPanels();
    setNavActive(navSession);
    setMobNavActive("chat");
});

closeSettings?.addEventListener("click", () => {
    closeAllPanels();
    setNavActive(navSession);
    setMobNavActive("chat");
});

backdrop?.addEventListener("click", () => {
    closeAllPanels();
    setNavActive(navSession);
    setMobNavActive("chat");
});

// System status buttons
welcomeSensorIcon?.addEventListener("click", () => showSystemStatus("welcome"));
sessionSensorBtn?.addEventListener("click", () => showSystemStatus("session"));


/* ─── Initial Health Check ────────────────────────────────────── */

(async function checkHealth() {
    try {
        const data = await api("/api/health");
        if (data.ok) {
            welcomeConn.textContent = "Server Ready";
        }
    } catch (_) {
        welcomeConn.textContent = "Server Offline";
    }
})();

initGlimmerReveals();
