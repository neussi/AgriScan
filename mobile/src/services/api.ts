import {
  DiagnosisResponse,
  DiseaseCard,
  HistoryItem,
  RiskRequest,
  RiskResponse,
} from "../types/agriscan";

/**
 * Remplacer par l'IP locale du PC sur le meme Wi-Fi lors des tests sur smartphone Android
 * (ex: http://192.168.1.20:8000). En emulateur Android, utiliser http://10.0.2.2:8000.
 */
export const API_BASE_URL = "http://10.0.2.2:8000";

async function handleJson<T>(resp: Response): Promise<T> {
  if (!resp.ok) {
    const err = await resp.json().catch(() => ({ detail: "Erreur serveur" }));
    throw new Error(err.detail || `Erreur HTTP ${resp.status}`);
  }
  return resp.json() as Promise<T>;
}

export async function checkHealth(): Promise<{ status: string }> {
  const resp = await fetch(`${API_BASE_URL}/api/v1/health`);
  return handleJson(resp);
}

export async function diagnoseLeaf(imageUri: string): Promise<DiagnosisResponse> {
  const form = new FormData();
  form.append("file", {
    uri: imageUri,
    name: "leaf.jpg",
    type: "image/jpeg",
  } as unknown as Blob);

  const resp = await fetch(`${API_BASE_URL}/api/v1/diagnose`, {
    method: "POST",
    body: form,
  });
  return handleJson<DiagnosisResponse>(resp);
}

export async function fetchDiseases(culture?: string): Promise<DiseaseCard[]> {
  const q = culture ? `?culture=${encodeURIComponent(culture)}` : "";
  const resp = await fetch(`${API_BASE_URL}/api/v1/diseases${q}`);
  return handleJson<DiseaseCard[]>(resp);
}

export async function predictRisk(payload: RiskRequest): Promise<RiskResponse> {
  const resp = await fetch(`${API_BASE_URL}/api/v1/risk/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return handleJson<RiskResponse>(resp);
}

export async function fetchHistory(culture?: string): Promise<HistoryItem[]> {
  const q = culture ? `?culture=${encodeURIComponent(culture)}` : "";
  const resp = await fetch(`${API_BASE_URL}/api/v1/history${q}`);
  return handleJson<HistoryItem[]>(resp);
}

export async function deleteHistoryItem(id: number): Promise<void> {
  const resp = await fetch(`${API_BASE_URL}/api/v1/history/${id}`, { method: "DELETE" });
  await handleJson(resp);
}

export async function clearHistory(): Promise<void> {
  const resp = await fetch(`${API_BASE_URL}/api/v1/history`, { method: "DELETE" });
  await handleJson(resp);
}
