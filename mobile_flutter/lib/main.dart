import 'dart:io';

import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

import 'services/agriscan_api.dart';

void main() {
  runApp(const AgriScanApp());
}

class AgriScanApp extends StatelessWidget {
  const AgriScanApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'AgriScan',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xFF1B5E3F)),
        useMaterial3: true,
      ),
      home: const HomeShell(),
    );
  }
}

class HomeShell extends StatefulWidget {
  const HomeShell({super.key});

  @override
  State<HomeShell> createState() => _HomeShellState();
}

class _HomeShellState extends State<HomeShell> {
  int _index = 0;
  final _api = AgriScanApi();

  @override
  Widget build(BuildContext context) {
    final pages = [
      DiagnoseScreen(api: _api),
      RiskScreen(api: _api),
      DiseasesScreen(api: _api),
      HistoryScreen(api: _api),
    ];

    return Scaffold(
      appBar: AppBar(
        title: const Text('AgriScan', style: TextStyle(fontWeight: FontWeight.bold)),
        backgroundColor: const Color(0xFF1B5E3F),
        foregroundColor: Colors.white,
      ),
      body: pages[_index],
      bottomNavigationBar: NavigationBar(
        selectedIndex: _index,
        onDestinationSelected: (i) => setState(() => _index = i),
        destinations: const [
          NavigationDestination(icon: Icon(Icons.camera_alt_outlined), label: 'Diagnostic'),
          NavigationDestination(icon: Icon(Icons.shield_outlined), label: 'Risque'),
          NavigationDestination(icon: Icon(Icons.menu_book_outlined), label: 'Fiches'),
          NavigationDestination(icon: Icon(Icons.history), label: 'Historique'),
        ],
      ),
    );
  }
}

class DiagnoseScreen extends StatefulWidget {
  final AgriScanApi api;
  const DiagnoseScreen({super.key, required this.api});

  @override
  State<DiagnoseScreen> createState() => _DiagnoseScreenState();
}

class _DiagnoseScreenState extends State<DiagnoseScreen> {
  final _picker = ImagePicker();
  File? _image;
  bool _loading = false;
  Map<String, dynamic>? _result;
  String? _error;

  Future<void> _pickAndDiagnose(ImageSource source) async {
    final picked = await _picker.pickImage(source: source, imageQuality: 85);
    if (picked == null) return;
    setState(() {
      _image = File(picked.path);
      _loading = true;
      _error = null;
      _result = null;
    });
    try {
      final res = await widget.api.diagnoseLeaf(_image!);
      setState(() => _result = res);
    } catch (e) {
      setState(() => _error = e.toString());
    } finally {
      setState(() => _loading = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        const Text(
          'Photographiez une feuille de manioc, maïs ou tomate',
          style: TextStyle(fontSize: 16, fontWeight: FontWeight.w600),
        ),
        const SizedBox(height: 12),
        Row(
          children: [
            Expanded(
              child: FilledButton.icon(
                onPressed: _loading ? null : () => _pickAndDiagnose(ImageSource.camera),
                icon: const Icon(Icons.camera_alt),
                label: const Text('Caméra'),
              ),
            ),
            const SizedBox(width: 10),
            Expanded(
              child: OutlinedButton.icon(
                onPressed: _loading ? null : () => _pickAndDiagnose(ImageSource.gallery),
                icon: const Icon(Icons.photo_library),
                label: const Text('Galerie'),
              ),
            ),
          ],
        ),
        if (_image != null) ...[
          const SizedBox(height: 14),
          ClipRRect(
            borderRadius: BorderRadius.circular(12),
            child: Image.file(_image!, height: 220, fit: BoxFit.cover),
          ),
        ],
        if (_loading) ...[
          const SizedBox(height: 20),
          const Center(child: CircularProgressIndicator()),
        ],
        if (_error != null) ...[
          const SizedBox(height: 14),
          Text(_error!, style: const TextStyle(color: Colors.red)),
        ],
        if (_result != null) ...[
          const SizedBox(height: 16),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(14),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text('Culture : ${_result!['culture']}', style: const TextStyle(color: Colors.grey)),
                  const SizedBox(height: 4),
                  Text(
                    '${_result!['nom_fr']}',
                    style: const TextStyle(fontSize: 19, fontWeight: FontWeight.bold, color: Color(0xFF1B5E3F)),
                  ),
                  const SizedBox(height: 4),
                  Text('${_result!['message_confiance']}'),
                  const Divider(height: 20),
                  Text('Origine : ${_result!['fiche_agronomique']['origine']}'),
                  const SizedBox(height: 8),
                  const Text('Prévention :', style: TextStyle(fontWeight: FontWeight.bold)),
                  ...(_result!['fiche_agronomique']['prevention'] as List).map((e) => Text('• $e')),
                  const SizedBox(height: 10),
                  Container(
                    padding: const EdgeInsets.all(10),
                    decoration: BoxDecoration(
                      color: const Color(0xFFFDF6E7),
                      borderRadius: BorderRadius.circular(8),
                    ),
                    child: Text(
                      'À noter : ${_result!['avertissement']}',
                      style: const TextStyle(fontSize: 12, color: Color(0xFF6B470B)),
                    ),
                  ),
                ],
              ),
            ),
          ),
        ],
      ],
    );
  }
}

class RiskScreen extends StatefulWidget {
  final AgriScanApi api;
  const RiskScreen({super.key, required this.api});

  @override
  State<RiskScreen> createState() => _RiskScreenState();
}

class _RiskScreenState extends State<RiskScreen> {
  String _culture = 'Tomate';
  String _stade = 'Floraison';
  String _zone = 'Zone forestiere humide';
  String _saison = 'Saison des pluies';
  String _traitement = 'Aucun';
  String _maladiesObs = 'Oui';
  double _temp = 25;
  double _hum = 82;
  double _pluie = 70;
  bool _loading = false;
  Map<String, dynamic>? _result;

  Future<void> _submit() async {
    setState(() => _loading = true);
    try {
      final res = await widget.api.predictRisk({
        'type_culture': _culture,
        'stade_croissance': _stade,
        'localisation': _zone,
        'saison': _saison,
        'temperature': _temp,
        'humidite': _hum,
        'pluviometrie': _pluie,
        'traitement_utilise': _traitement,
        'maladies_deja_observees': _maladiesObs,
        'date_plantation': '2026-09-15',
      });
      setState(() => _result = res);
    } finally {
      setState(() => _loading = false);
    }
  }

  Color _parseHex(String hex) => Color(int.parse(hex.replaceFirst('#', '0xFF')));

  @override
  Widget build(BuildContext context) {
    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        DropdownButtonFormField<String>(
          value: _culture,
          decoration: const InputDecoration(labelText: 'Type de culture'),
          items: const ['Manioc', 'Mais', 'Tomate']
              .map((v) => DropdownMenuItem(value: v, child: Text(v)))
              .toList(),
          onChanged: (v) => setState(() => _culture = v!),
        ),
        const SizedBox(height: 8),
        DropdownButtonFormField<String>(
          value: _stade,
          decoration: const InputDecoration(labelText: 'Stade de croissance'),
          items: const ['Semis', 'Croissance vegetative', 'Floraison', 'Fructification']
              .map((v) => DropdownMenuItem(value: v, child: Text(v)))
              .toList(),
          onChanged: (v) => setState(() => _stade = v!),
        ),
        const SizedBox(height: 8),
        DropdownButtonFormField<String>(
          value: _zone,
          decoration: const InputDecoration(labelText: 'Localisation'),
          items: const ['Zone forestiere humide', 'Hauts plateaux', 'Savane humide', 'Zone seche']
              .map((v) => DropdownMenuItem(value: v, child: Text(v)))
              .toList(),
          onChanged: (v) => setState(() => _zone = v!),
        ),
        const SizedBox(height: 8),
        DropdownButtonFormField<String>(
          value: _saison,
          decoration: const InputDecoration(labelText: 'Saison'),
          items: const ['Saison des pluies', 'Intersaison', 'Saison seche']
              .map((v) => DropdownMenuItem(value: v, child: Text(v)))
              .toList(),
          onChanged: (v) => setState(() => _saison = v!),
        ),
        const SizedBox(height: 10),
        Text('Température : ${_temp.toStringAsFixed(0)} °C'),
        Slider(value: _temp, min: 14, max: 42, onChanged: (v) => setState(() => _temp = v)),
        Text('Humidité : ${_hum.toStringAsFixed(0)} %'),
        Slider(value: _hum, min: 20, max: 99, onChanged: (v) => setState(() => _hum = v)),
        Text('Pluviométrie : ${_pluie.toStringAsFixed(0)} mm'),
        Slider(value: _pluie, min: 0, max: 180, onChanged: (v) => setState(() => _pluie = v)),
        DropdownButtonFormField<String>(
          value: _traitement,
          decoration: const InputDecoration(labelText: 'Traitement utilisé'),
          items: const ['Aucun', 'Biologique', 'Fongicide', 'Insecticide chimique']
              .map((v) => DropdownMenuItem(value: v, child: Text(v)))
              .toList(),
          onChanged: (v) => setState(() => _traitement = v!),
        ),
        const SizedBox(height: 8),
        DropdownButtonFormField<String>(
          value: _maladiesObs,
          decoration: const InputDecoration(labelText: 'Maladies déjà observées'),
          items: const ['Oui', 'Non']
              .map((v) => DropdownMenuItem(value: v, child: Text(v)))
              .toList(),
          onChanged: (v) => setState(() => _maladiesObs = v!),
        ),
        const SizedBox(height: 14),
        FilledButton(
          onPressed: _loading ? null : _submit,
          child: const Text('Estimer le risque'),
        ),
        if (_result != null) ...[
          const SizedBox(height: 14),
          Card(
            color: _parseHex(_result!['couleur_hex']).withOpacity(0.1),
            child: Padding(
              padding: const EdgeInsets.all(14),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    '${_result!['niveau_risque_affichage']}',
                    style: TextStyle(
                      fontSize: 19,
                      fontWeight: FontWeight.bold,
                      color: _parseHex(_result!['couleur_hex']),
                    ),
                  ),
                  const SizedBox(height: 8),
                  const Text('Facteurs explicatifs :', style: TextStyle(fontWeight: FontWeight.bold)),
                  ...(_result!['facteurs_explicatifs'] as List).map((e) => Text('• $e')),
                ],
              ),
            ),
          ),
        ],
      ],
    );
  }
}

class DiseasesScreen extends StatelessWidget {
  final AgriScanApi api;
  const DiseasesScreen({super.key, required this.api});

  @override
  Widget build(BuildContext context) {
    return FutureBuilder<List<dynamic>>(
      future: api.listDiseases(),
      builder: (context, snap) {
        if (!snap.hasData) return const Center(child: CircularProgressIndicator());
        final items = snap.data!;
        return ListView.builder(
          padding: const EdgeInsets.all(12),
          itemCount: items.length,
          itemBuilder: (_, i) {
            final f = items[i];
            return Card(
              child: ListTile(
                title: Text(f['nom_fr'], style: const TextStyle(fontWeight: FontWeight.bold)),
                subtitle: Text('${f['culture']} • ${f['origine']}'),
              ),
            );
          },
        );
      },
    );
  }
}

class HistoryScreen extends StatefulWidget {
  final AgriScanApi api;
  const HistoryScreen({super.key, required this.api});

  @override
  State<HistoryScreen> createState() => _HistoryScreenState();
}

class _HistoryScreenState extends State<HistoryScreen> {
  late Future<List<dynamic>> _future;

  @override
  void initState() {
    super.initState();
    _future = widget.api.listHistory();
  }

  @override
  Widget build(BuildContext context) {
    return FutureBuilder<List<dynamic>>(
      future: _future,
      builder: (context, snap) {
        if (!snap.hasData) return const Center(child: CircularProgressIndicator());
        final items = snap.data!;
        if (items.isEmpty) {
          return const Center(child: Text('Aucune analyse enregistrée.'));
        }
        return ListView.builder(
          padding: const EdgeInsets.all(12),
          itemCount: items.length,
          itemBuilder: (_, i) {
            final it = items[i];
            return Card(
              child: ListTile(
                title: Text('${it['summary']}'),
                subtitle: Text('${it['culture']} • ${it['level_or_confidence']}'),
                trailing: IconButton(
                  icon: const Icon(Icons.delete_outline, color: Colors.red),
                  onPressed: () async {
                    await widget.api.deleteHistoryItem(it['id']);
                    setState(() => _future = widget.api.listHistory());
                  },
                ),
              ),
            );
          },
        );
      },
    );
  }
}
