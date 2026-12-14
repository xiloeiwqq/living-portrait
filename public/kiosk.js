import { LivingPortrait, speechMotion } from "./portrait.js";

const byId = (id) => document.getElementById(id);
const kiosk = document.querySelector(".kiosk");
const sections = ["ready", "listening", "searching", "answer"];
const caption = document.querySelector(".portrait__caption");
const notice = document.querySelector(".notice");
const question = byId("question");
const transcript = byId("transcript");
const directory = byId("question-directory");
const directorySearch = byId("directory-search");
const portrait = new LivingPortrait(byId("portrait-still"), byId("portrait-motion"));
const portraitVideo = byId("portrait-video");
const maxRecordingMs = 12_000;

let operation = new AbortController();
let capture;
let playback;
let recordingTimer;
let idleTimer;
let directoryRequest;
let directoryQuestions;

function setCaption(text = "") {
  caption.textContent = text;
  caption.hidden = !text;
}

function show(state, focus) {
  kiosk.dataset.state = state;
  if (state !== "listening") delete kiosk.dataset.listening;
  for (const id of sections) byId(id).hidden = id !== state;
  if (focus) byId(focus).focus();
}

function showNotice(text = "") {
  notice.textContent = text;
  notice.hidden = !text;
}

function updateComposer() {
  const hasText = Boolean(question.value.trim());
  byId("record").hidden = hasText;
  byId("send").hidden = !hasText;
}

function releaseTracks(stream) {
  for (const track of stream.getTracks()) track.stop();
}

function stopCapture() {
  clearTimeout(recordingTimer);
  if (!capture) return;
  const { recorder, chunks } = capture;
  capture = undefined;
  recorder.ondataavailable = recorder.onstop = recorder.onerror = null;
  if (recorder.state !== "inactive") recorder.stop();
  releaseTracks(recorder.stream);
  chunks.length = 0;
}

function stopPlayback() {
  portrait.stopSpeaking();
  delete kiosk.dataset.neuralPortrait;
  if (!playback) return;
  const { audio, url } = playback;
  playback = undefined;
  audio.onplaying = audio.onended = audio.onerror = null;
  audio.pause();
  audio.removeAttribute("src");
  audio.load();
  URL.revokeObjectURL(url);
}

function reset({ message = "", focus = true } = {}) {
  operation.abort();
  operation = new AbortController();
  clearTimeout(idleTimer);
  stopCapture();
  stopPlayback();
  delete kiosk.dataset.speaking;
  setCaption();
  showNotice(message);
  question.value = "";
  transcript.value = "";
  byId("answer-text").textContent = "";
  byId("source").textContent = "";
  byId("voice-status").textContent = "";
  updateComposer();
  show("ready", focus ? "record" : undefined);
}

async function request(path, signal, options = {}, timeout = 10000) {
  const response = await fetch(path, {
    ...options,
    signal: AbortSignal.any([signal, AbortSignal.timeout(timeout)]),
    cache: "no-store",
  });
  if (!response.ok) throw new Error(`The kiosk API returned ${response.status}`);
  return response;
}

function showListening(title, hint, { canStop = false, canConfirm = false } = {}) {
  byId("listening-title").textContent = title;
  byId("listening-hint").textContent = hint;
  byId("confirm-form").hidden = !canConfirm;
  byId("recording-controls").hidden = canConfirm;
  byId("finish").hidden = !canStop;
  byId("confirm").disabled = !transcript.value.trim();
  show("listening", "listening-title");
  kiosk.toggleAttribute("data-listening", canStop);
  setCaption(canStop ? "Слушаю" : "");
}

function finishRecording() {
  if (!capture || capture.recorder.state !== "recording") return;
  clearTimeout(recordingTimer);
  capture.recorder.stop();
  releaseTracks(capture.recorder.stream);
  showListening("Распознаю вопрос", "Проверяю запись. Это займёт несколько секунд.");
}

async function toPcm(blob) {
  // Decoding through a 16 kHz context also resamples the browser's recording.
  const decoder = new OfflineAudioContext(1, 1, 16000);
  const decoded = await decoder.decodeAudioData(await blob.arrayBuffer());
  const mono = decoded.getChannelData(0);
  const buffer = new ArrayBuffer(mono.length * 2);
  const pcm = new DataView(buffer);
  for (let i = 0; i < mono.length; i++) {
    const sample = Math.max(-1, Math.min(1, mono[i]));
    pcm.setInt16(i * 2, sample * (sample < 0 ? 32768 : 32767), true);
  }
  return new Uint8Array(buffer);
}

async function recognize(recorded, signal) {
  const { recorder, chunks } = recorded;
  clearTimeout(recordingTimer);
  capture = undefined;
  releaseTracks(recorder.stream);
  recorder.ondataavailable = recorder.onstop = recorder.onerror = null;
  showListening("Распознаю вопрос", "Проверяю запись. Это займёт несколько секунд.");
  const blob = new Blob(chunks, { type: recorder.mimeType });
  chunks.length = 0;
  let pcm;
  try {
    if (blob.size) {
      try {
        pcm = await toPcm(blob);
      } catch {
        if (!signal.aborted) askToRepeat();
        return;
      }
    }
    if (signal.aborted) return;
    if (!pcm?.length) {
      askToRepeat();
      return;
    }
    const result = await request("/api/transcribe", signal, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: pcm,
    });
    const { text } = await result.json();
    if (signal.aborted) return;
    if (!text) {
      askToRepeat();
      return;
    }
    transcript.value = text;
    showListening("Подтвердите вопрос", "Проверьте распознанный текст. При необходимости его можно исправить.", { canConfirm: true });
  } catch {
    if (!signal.aborted) reset({ message: "Сервис распознавания недоступен. Попробуйте ещё раз или введите вопрос текстом." });
  } finally {
    pcm?.fill(0);
  }
}

function askToRepeat() {
  reset({ message: "Не удалось разобрать речь. Повторите запись или введите вопрос текстом." });
}

function microphoneError(error) {
  if (error.name === "NotAllowedError" || error.name === "SecurityError") {
    return "Разрешите доступ к микрофону в браузере или введите вопрос текстом.";
  }
  if (error.name === "NotFoundError") {
    return "Микрофон не найден. Подключите микрофон или введите вопрос текстом.";
  }
  return "Запись недоступна. Проверьте микрофон или введите вопрос текстом.";
}

async function startRecording() {
  reset({ focus: false });
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
    reset({ message: "Запись недоступна в этом браузере. Введите вопрос текстом." });
    return;
  }
  const { signal } = operation;
  showListening("Подключаю микрофон", "Если браузер запросит доступ, разрешите запись.");
  recordingTimer = setTimeout(() => {
    reset({ message: "Микрофон не ответил. Попробуйте ещё раз или введите вопрос текстом." });
  }, 20_000);
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
    });
    if (signal.aborted) {
      releaseTracks(stream);
      return;
    }
    clearTimeout(recordingTimer);
    const recorder = new MediaRecorder(stream);
    const recorded = { recorder, chunks: [] };
    capture = recorded;
    recorder.ondataavailable = ({ data }) => {
      if (!signal.aborted && data.size) recorded.chunks.push(data);
    };
    recorder.onstop = () => {
      if (!signal.aborted) void recognize(recorded, signal);
    };
    recorder.onerror = () => {
      if (!signal.aborted) reset({ message: "Не удалось записать вопрос. Попробуйте ещё раз." });
    };
    recorder.start();
    recordingTimer = setTimeout(finishRecording, maxRecordingMs);
    showListening("Слушаю ваш вопрос", "Говорите, затем нажмите «Готово». Запись длится до 12 секунд.", { canStop: true });
  } catch (error) {
    if (stream) releaseTracks(stream);
    if (!signal.aborted) reset({ message: microphoneError(error) });
  }
}

function finishVoice(message = "", allowReplay = false) {
  clearTimeout(idleTimer);
  delete kiosk.dataset.speaking;
  setCaption();
  byId("stop-voice").hidden = true;
  byId("next-record").hidden = false;
  const status = byId("voice-status");
  status.textContent = message;
  status.hidden = !message;
  byId("replay").hidden = !allowReplay;
  if (!allowReplay) stopPlayback();
  idleTimer = setTimeout(() => reset({ focus: false }), 30_000);
}

async function playVoice(current, signal) {
  clearTimeout(idleTimer);
  byId("replay").hidden = true;
  byId("next-record").hidden = true;
  byId("stop-voice").hidden = false;
  byId("voice-status").hidden = true;
  idleTimer = setTimeout(() => {
    if (current.fallback) current.onError();
    else finishVoice("Озвучка не запустилась.");
  }, 6000);
  try {
    await current.audio.play();
  } catch (error) {
    if (!signal.aborted && playback === current) {
      const blocked = error.name === "NotAllowedError";
      if (blocked) finishVoice("Нажмите «Озвучить», чтобы услышать ответ.", true);
      else current.onError();
    }
  }
}

async function playAnswerMedia(audio, blob, signal, { poseAt, fallback } = {}) {
  const url = URL.createObjectURL(blob);
  const current = {
    audio,
    url,
    fallback,
    onError() {
      if (playback !== current || signal.aborted) return;
      if (fallback) {
        stopPlayback();
        clearTimeout(idleTimer);
        delete kiosk.dataset.speaking;
        setCaption();
        void fallback();
      } else {
        finishVoice("Не удалось воспроизвести ответ.");
      }
    },
  };
  playback = current;
  audio.onplaying = () => {
    if (playback !== current) return;
    kiosk.dataset.speaking = "";
    if (poseAt) portrait.speak(audio, poseAt);
    else kiosk.dataset.neuralPortrait = "";
    setCaption("Отвечаю");
    clearTimeout(idleTimer);
    idleTimer = setTimeout(() => finishVoice("Озвучка прервана из-за сбоя."), Math.max(12_000, audio.duration * 1000 + 5000) || 30_000);
  };
  audio.onended = () => finishVoice();
  audio.onerror = current.onError;
  audio.src = url;
  await playVoice(current, signal);
}

async function prepareSpeech(id, signal) {
  try {
    const [blob, timing] = await Promise.all([
      request(`/api/voice/${id}`, signal).then((response) => response.blob()),
      request(`/api/voice-timing/${id}`, signal, {}, 5000).then((response) => response.json()).catch(() => null),
    ]);
    if (signal.aborted) return;
    const poseAt = await speechMotion(blob, timing?.timings);
    if (signal.aborted) return;
    await playAnswerMedia(new Audio(), blob, signal, { poseAt });
  } catch {
    if (!signal.aborted) finishVoice("Озвучка недоступна. Ответ можно прочитать на экране.");
  }
}

async function prepareVoice(entry, signal) {
  const id = encodeURIComponent(entry.id);
  let video;
  const deadline = performance.now() + 45_000;
  try {
    while (!signal.aborted && performance.now() < deadline) {
      const response = await request(`/api/avatar/${id}`, signal, {}, 3000);
      if (response.status !== 202) {
        video = await response.blob();
        break;
      }
      byId("voice-status").textContent = "Готовлю видеоответ…";
      await new Promise((resolve) => setTimeout(resolve, 900));
    }
  } catch {
    // Audio playback can still start if the local generator is unavailable.
  }
  if (signal.aborted) return;
  if (video) {
    await playAnswerMedia(portraitVideo, video, signal, { fallback: () => prepareSpeech(id, signal) });
  } else {
    await prepareSpeech(id, signal);
  }
}

function showSource(source) {
  const field = byId("source");
  field.replaceChildren();
  field.hidden = !source;
  if (!source) return;

  const label = `${source.title} · ${source.section}`;
  if (!source.url) {
    field.textContent = `Источник: ${label}`;
    return;
  }

  const link = document.createElement("a");
  link.href = source.url;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  link.textContent = label;
  field.append("Источник: ", link);
}

async function findAnswer(text) {
  if (!text.trim()) return;
  reset({ focus: false });
  const { signal } = operation;
  show("searching", "search-title");
  portrait.blink();
  setCaption("Ищу ответ");
  try {
    const [response] = await Promise.all([
      request("/api/answer", signal, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: text.trim() }),
      }),
      new Promise((resolve) => setTimeout(resolve, 420)),
    ]);
    const entry = await response.json();
    if (signal.aborted) return;
    byId("answer-text").textContent = entry.answer;
    showSource(entry.source);
    byId("voice-status").textContent = "Готовлю озвучку…";
    byId("voice-status").hidden = false;
    byId("stop-voice").hidden = false;
    byId("next-record").hidden = true;
    byId("replay").hidden = true;
    setCaption();
    show("answer", "answer-title");
    byId("answer-content").scrollTop = 0;
    await prepareVoice(entry, signal);
  } catch {
    if (!signal.aborted) reset({ message: "Сервис не ответил. Задайте вопрос ещё раз." });
  }
}

async function loadSuggestions() {
  try {
    const response = await request("/api/suggestions", new AbortController().signal);
    const { questions } = await response.json();
    for (const text of questions) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "chip";
      button.textContent = text;
      button.addEventListener("click", () => void findAnswer(text));
      byId("open-directory").before(button);
    }
  } catch {
    // Voice and text entry remain available.
  }
}

function showDirectoryStatus(text = "") {
  const status = byId("directory-status");
  status.textContent = text;
  status.hidden = !text;
}

function directoryTokens(text) {
  return text.toLocaleLowerCase("ru").replaceAll("ё", "е").match(/[а-яa-z0-9]+/g) || [];
}

function renderDirectory() {
  const query = directoryTokens(directorySearch.value);
  const groups = new Map();
  for (const { category, question, aliases } of directoryQuestions) {
    const text = directoryTokens([category, question, ...aliases].join(" ")).join(" ");
    if (!query.every((token) => text.includes(token))) continue;
    if (!groups.has(category)) groups.set(category, []);
    groups.get(category).push(question);
  }

  const results = byId("directory-results");
  results.replaceChildren();
  results.scrollTop = 0;
  for (const [category, questions] of groups) {
    const section = document.createElement("section");
    section.className = "directory-group";
    const title = document.createElement("h3");
    title.textContent = category;
    const list = document.createElement("ul");
    for (const text of questions) {
      const item = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      button.className = "button directory-question";
      button.textContent = text;
      button.addEventListener("click", () => {
        directory.close();
        void findAnswer(text);
      });
      item.append(button);
      list.append(item);
    }
    section.append(title, list);
    results.append(section);
  }
  showDirectoryStatus(groups.size ? "" : "Подходящих вопросов не найдено.");
}

async function openDirectory() {
  directorySearch.value = "";
  directory.showModal();
  if (directoryQuestions) {
    renderDirectory();
    return;
  }
  directoryRequest = new AbortController();
  const { signal } = directoryRequest;
  showDirectoryStatus("Загружаю список вопросов…");
  try {
    const response = await request("/api/questions", signal);
    const { questions } = await response.json();
    if (signal.aborted) return;
    directoryQuestions = questions;
    renderDirectory();
  } catch {
    if (!signal.aborted) showDirectoryStatus("Список недоступен. Закройте его и попробуйте ещё раз.");
  }
}

byId("open-directory").addEventListener("click", openDirectory);
directorySearch.addEventListener("input", () => {
  if (directoryQuestions) renderDirectory();
});
directory.addEventListener("close", () => {
  directoryRequest?.abort();
  directorySearch.value = "";
});

byId("record").addEventListener("click", startRecording);
byId("next-record").addEventListener("click", startRecording);
byId("retry").addEventListener("click", startRecording);
byId("finish").addEventListener("click", finishRecording);
byId("replay").addEventListener("click", () => {
  if (playback) void playVoice(playback, operation.signal);
});
for (const id of ["cancel-recording", "cancel-search", "stop-voice", "next-question"]) {
  byId(id).addEventListener("click", () => reset());
}

for (const [field, form, onEdit] of [
  [question, "question-form", updateComposer],
  [transcript, "confirm-form", () => { byId("confirm").disabled = !transcript.value.trim(); }],
]) {
  const element = byId(form);
  field.addEventListener("input", onEdit);
  field.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      element.requestSubmit();
    }
  });
  element.addEventListener("submit", (event) => {
    event.preventDefault();
    void findAnswer(field.value);
  });
}

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && kiosk.dataset.state !== "ready") reset();
});
window.addEventListener("pagehide", () => {
  if (directory.open) directory.close();
  reset({ focus: false });
});
updateComposer();
void loadSuggestions();
