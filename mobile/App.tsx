import React, { useEffect, useState } from "react";
import { SafeAreaView, StyleSheet, Text, View } from "react-native";
import { StatusBar } from "expo-status-bar";
import { COLORS } from "./src/constants/theme";
import { API_BASE_URL, checkHealth } from "./src/services/api";

export default function App() {
  const [apiStatus, setApiStatus] = useState<string>("Connexion en cours...");

  useEffect(() => {
    checkHealth()
      .then(() => setApiStatus("API AgriScan connectee"))
      .catch(() => setApiStatus(`API non joignable (${API_BASE_URL})`));
  }, []);

  return (
    <SafeAreaView style={styles.container}>
      <StatusBar style="light" />
      <View style={styles.header}>
        <Text style={styles.title}>AgriScan</Text>
        <Text style={styles.subtitle}>Diagnostic et prediction des maladies des plantes</Text>
      </View>
      <View style={styles.card}>
        <Text style={styles.label}>Statut du serveur REST</Text>
        <Text style={styles.status}>{apiStatus}</Text>
      </View>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: COLORS.background },
  header: { backgroundColor: COLORS.primary, padding: 20, paddingTop: 32 },
  title: { color: "#FFFFFF", fontSize: 26, fontWeight: "700" },
  subtitle: { color: COLORS.primaryLight, fontSize: 13, marginTop: 4 },
  card: {
    margin: 16,
    padding: 16,
    backgroundColor: COLORS.surface,
    borderRadius: 10,
    borderWidth: 1,
    borderColor: COLORS.border,
  },
  label: { color: COLORS.textMuted, fontSize: 12, fontWeight: "600" },
  status: { color: COLORS.textDark, fontSize: 16, fontWeight: "700", marginTop: 6 },
});
