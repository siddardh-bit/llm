import React, { useState, useEffect } from 'react';
import { 
  StyleSheet, Text, View, TextInput, TouchableOpacity, 
  ActivityIndicator, SafeAreaView, StatusBar, ScrollView 
} from 'react-native';
import { WebView } from 'react-native-webview';

export default function App() {
  const [serverIp, setServerIp] = useState('192.168.1.100:8000'); // Default IP to replace
  const [showWebView, setShowWebView] = useState(false);
  const [loading, setLoading] = useState(false);
  const [status, setStatus] = useState('DISCONNECTED');
  const [kpis, setKpis] = useState(null);

  // Helper to build URL with correct protocol (http vs https)
  const getBaseUrl = () => {
    if (!serverIp) return '';
    // If it's a domain name (contains . but is not a raw IP or localhost), use https for iOS ATS compliance
    const isDomain = serverIp.includes('.') && !/^\d+\.\d+\.\d+\.\d+(:\d+)?$/.test(serverIp) && !serverIp.includes('localhost');
    const protocol = isDomain ? 'https' : 'http';
    return `${protocol}://${serverIp}`;
  };
  
  // Periodically fetch KPIs if connected
  useEffect(() => {
    let interval = null;
    
    const fetchTelemetry = async () => {
      const url = `${getBaseUrl()}/state`;
      try {
        const response = await fetch(url, {
          headers: { 'Bypass-Tunnel-Reminder': 'true' }
        });
        if (response.ok) {
          const data = await response.json();
          if (data && data.kpis) {
            setKpis(data.kpis);
            setStatus('CONNECTED');
          }
        } else {
          setStatus('DISCONNECTED');
        }
      } catch (e) {
        setStatus('DISCONNECTED');
      }
    };
    
    // Initial fetch
    fetchTelemetry();
    
    // Set periodic polling
    interval = setInterval(fetchTelemetry, 2500);
    
    return () => {
      if (interval) clearInterval(interval);
    };
  }, [serverIp]);

  // Natively trigger mode switch
  const handleSetMode = async (mode) => {
    const url = `${getBaseUrl()}/manager-mode`;
    try {
      setLoading(true);
      await fetch(url, {
        method: 'POST',
        headers: { 
          'Content-Type': 'application/json',
          'Bypass-Tunnel-Reminder': 'true'
        },
        body: JSON.stringify({ mode })
      });
    } catch (e) {
      alert('Failed to update manager mode');
    } finally {
      setLoading(false);
    }
  };

  // Natively trigger force congestion
  const handleForceCongestion = async () => {
    const url = `${getBaseUrl()}/force-congestion`;
    try {
      setLoading(true);
      await fetch(url, { 
        method: 'POST',
        headers: { 'Bypass-Tunnel-Reminder': 'true' }
      });
      alert('Congestion event injected into power grid!');
    } catch (e) {
      alert('Failed to force congestion');
    } finally {
      setLoading(false);
    }
  };

  // Natively trigger reset
  const handleReset = async () => {
    const url = `${getBaseUrl()}/reset`;
    try {
      setLoading(true);
      await fetch(url, { 
        method: 'POST',
        headers: { 'Bypass-Tunnel-Reminder': 'true' }
      });
      alert('Grid state reset.');
    } catch (e) {
      alert('Reset failed.');
    } finally {
      setLoading(false);
    }
  };

  if (showWebView) {
    // Render high-fidelity WebGL 3D Room inside WebView
    const webViewUrl = `${getBaseUrl()}/`;
    return (
      <SafeAreaView style={styles.webContainer}>
        <StatusBar barStyle="light-content" backgroundColor="#0B0F19" />
        <WebView 
          source={{ 
            uri: webViewUrl,
            headers: { 'Bypass-Tunnel-Reminder': 'true' }
          }} 
          style={styles.webView}
          javaScriptEnabled={true}
          domStorageEnabled={true}
          startInLoadingState={true}
          renderLoading={() => (
            <View style={styles.loadingOverlay}>
              <ActivityIndicator size="large" color="#00F2FE" />
              <Text style={styles.loadingText}>Loading 3D Control Room...</Text>
            </View>
          )}
        />
        {/* Floating exit button to return to native UI */}
        <TouchableOpacity 
          style={styles.floatingButton} 
          onPress={() => setShowWebView(false)}
        >
          <Text style={styles.floatingButtonText}>← Native HUD</Text>
        </TouchableOpacity>
      </SafeAreaView>
    );
  }

  return (
    <SafeAreaView style={styles.container}>
      <StatusBar barStyle="light-content" backgroundColor="#0B0F19" />
      <ScrollView contentContainerStyle={styles.scrollContent}>
        
        {/* Title Header */}
        <View style={styles.header}>
          <Text style={styles.title}>GridPulse Mobile</Text>
          <Text style={styles.subtitle}>Research Control Room Terminal</Text>
          <Text style={styles.badge}>LIVE SIM — RESEARCH BUILD</Text>
        </View>

        {/* IP Input Card */}
        <View style={styles.card}>
          <Text style={styles.cardTitle}>CONNECTION STATUS</Text>
          <View style={styles.ipRow}>
            <TextInput
              style={styles.input}
              value={serverIp}
              onChangeText={setServerIp}
              placeholder="192.168.1.100:8000"
              placeholderTextColor="#555"
              autoCapitalize="none"
              autoCorrect={false}
            />
            <View style={[styles.statusDot, { backgroundColor: status === 'CONNECTED' ? '#00E676' : '#FF3B30' }]} />
          </View>
          <Text style={styles.statusText}>
            Server status: <Text style={{ color: status === 'CONNECTED' ? '#00E676' : '#FF3B30', fontWeight: 'bold' }}>{status}</Text>
          </Text>
        </View>

        {/* Native KPI Panel */}
        {kpis && (
          <View style={styles.card}>
            <Text style={styles.cardTitle}>GRID PERFORMANCE INDEX</Text>
            <View style={styles.kpiGrid}>
              <View style={styles.kpiCol}>
                <Text style={styles.kpiLabel}>Cleared events</Text>
                <Text style={styles.kpiValue}>{kpis.events_cleared_by_pricing} / {kpis.events_detected}</Text>
              </View>
              <View style={styles.kpiCol}>
                <Text style={styles.kpiLabel}>Forced shedding</Text>
                <Text style={[styles.kpiValue, { color: kpis.mw_shed > 0 ? '#FF3B30' : '#FFF' }]}>{kpis.mw_shed.toFixed(2)} MW</Text>
              </View>
              <View style={styles.kpiCol}>
                <Text style={styles.kpiLabel}>Min bus voltage</Text>
                <Text style={[styles.kpiValue, { color: kpis.min_voltage_pu < 0.95 ? '#FF3B30' : '#00F2FE' }]}>{kpis.min_voltage_pu.toFixed(3)} pu</Text>
              </View>
              <View style={styles.kpiCol}>
                <Text style={styles.kpiLabel}>Gen Cost</Text>
                <Text style={styles.kpiValue}>₹{kpis.generation_cost_rs.toLocaleString(undefined, {maximumFractionDigits:0})}</Text>
              </View>
            </View>
          </View>
        )}

        {/* Remote Controllers */}
        <View style={styles.card}>
          <Text style={styles.cardTitle}>REMOTE COORDINATOR CONTROLS</Text>
          
          <Text style={styles.label}>Switch Manager Mode</Text>
          <View style={styles.modeRow}>
            {['deterministic', 'llm_advised', 'llm'].map((mode) => (
              <TouchableOpacity
                key={mode}
                style={styles.modeButton}
                onPress={() => handleSetMode(mode)}
              >
                <Text style={styles.buttonText}>{mode.replace('_', ' ').toUpperCase()}</Text>
              </TouchableOpacity>
            ))}
          </View>

          <TouchableOpacity
            style={styles.actionButton}
            onPress={handleForceCongestion}
          >
            <Text style={styles.actionButtonText}>🚨 FORCE CONGESTION (1.8x)</Text>
          </TouchableOpacity>

          <TouchableOpacity
            style={[styles.actionButton, { backgroundColor: 'transparent', borderColor: '#444' }]}
            onPress={handleReset}
          >
            <Text style={[styles.actionButtonText, { color: '#888' }]}>🔄 Reset Simulation</Text>
          </TouchableOpacity>
        </View>

        {/* Launcher Button for 3D View */}
        <TouchableOpacity
          style={styles.launchButton}
          onPress={() => setShowWebView(true)}
          disabled={status !== 'CONNECTED'}
        >
          <Text style={styles.launchButtonText}>
            {status === 'CONNECTED' ? 'LAUNCH 3D CONTROL ROOM' : 'WAITING FOR CONNECTION...'}
          </Text>
        </TouchableOpacity>

        {loading && (
          <ActivityIndicator style={{ marginTop: 20 }} size="small" color="#00F2FE" />
        )}

      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#0B0F19',
  },
  scrollContent: {
    padding: 20,
  },
  header: {
    alignItems: 'center',
    marginBottom: 24,
    marginTop: 10,
  },
  title: {
    fontSize: 26,
    fontWeight: 'bold',
    color: '#00F2FE',
    letterSpacing: 1,
  },
  subtitle: {
    fontSize: 12,
    color: '#8E9BB0',
    marginTop: 4,
    fontFamily: 'monospace',
  },
  badge: {
    fontSize: 10,
    color: '#D8B4FE',
    backgroundColor: 'rgba(138, 43, 226, 0.2)',
    borderColor: 'rgba(138, 43, 226, 0.4)',
    borderWidth: 1,
    paddingHorizontal: 8,
    paddingVertical: 3,
    borderRadius: 4,
    marginTop: 10,
    fontWeight: 'bold',
  },
  card: {
    backgroundColor: 'rgba(255, 255, 255, 0.03)',
    borderColor: 'rgba(0, 242, 254, 0.1)',
    borderWidth: 1,
    borderRadius: 8,
    padding: 16,
    marginBottom: 16,
  },
  cardTitle: {
    fontSize: 10,
    color: '#8E9BB0',
    fontWeight: 'bold',
    letterSpacing: 1,
    marginBottom: 12,
    fontFamily: 'monospace',
  },
  ipRow: {
    flexDirection: 'row',
    alignItems: 'center',
    borderBottomWidth: 1,
    borderBottomColor: '#222',
    paddingBottom: 8,
    marginBottom: 8,
  },
  input: {
    flex: 1,
    color: '#FFF',
    fontSize: 16,
    fontFamily: 'monospace',
  },
  statusDot: {
    width: 10,
    height: 10,
    borderRadius: 5,
    marginLeft: 10,
  },
  statusText: {
    fontSize: 12,
    color: '#8E9BB0',
    fontFamily: 'monospace',
  },
  kpiGrid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
  },
  kpiCol: {
    width: '50%',
    marginBottom: 12,
  },
  kpiLabel: {
    fontSize: 10,
    color: '#555',
    fontFamily: 'monospace',
  },
  kpiValue: {
    fontSize: 15,
    color: '#FFF',
    fontWeight: 'bold',
    fontFamily: 'monospace',
    marginTop: 2,
  },
  label: {
    fontSize: 11,
    color: '#8E9BB0',
    marginBottom: 6,
    fontFamily: 'monospace',
  },
  modeRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginBottom: 16,
    gap: 8,
  },
  modeButton: {
    flex: 1,
    backgroundColor: 'rgba(255, 255, 255, 0.05)',
    borderWidth: 1,
    borderColor: '#333',
    paddingVertical: 8,
    borderRadius: 4,
    alignItems: 'center',
  },
  buttonText: {
    color: '#FFF',
    fontSize: 8,
    fontFamily: 'monospace',
  },
  actionButton: {
    backgroundColor: 'rgba(255, 59, 48, 0.1)',
    borderColor: '#FF3B30',
    borderWidth: 1,
    paddingVertical: 12,
    borderRadius: 4,
    alignItems: 'center',
    marginBottom: 10,
  },
  actionButtonText: {
    color: '#FF3B30',
    fontSize: 12,
    fontWeight: 'bold',
    fontFamily: 'monospace',
  },
  launchButton: {
    backgroundColor: '#00F2FE',
    paddingVertical: 15,
    borderRadius: 8,
    alignItems: 'center',
    marginTop: 10,
  },
  launchButtonText: {
    color: '#0B0F19',
    fontSize: 14,
    fontWeight: 'bold',
    letterSpacing: 0.5,
  },
  webContainer: {
    flex: 1,
    backgroundColor: '#0B0F19',
  },
  webView: {
    flex: 1,
    backgroundColor: '#0B0F19',
  },
  floatingButton: {
    position: 'absolute',
    top: 45,
    right: 20,
    backgroundColor: 'rgba(11, 15, 25, 0.85)',
    borderColor: 'rgba(0, 242, 254, 0.4)',
    borderWidth: 1,
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 20,
    zIndex: 999,
  },
  floatingButtonText: {
    color: '#00F2FE',
    fontSize: 11,
    fontWeight: 'bold',
    fontFamily: 'monospace',
  },
  loadingOverlay: {
    position: 'absolute',
    top: 0,
    left: 0,
    right: 0,
    bottom: 0,
    backgroundColor: '#0B0F19',
    justifyContent: 'center',
    alignItems: 'center',
  },
  loadingText: {
    color: '#8E9BB0',
    fontSize: 12,
    fontFamily: 'monospace',
    marginTop: 16,
  },
});
