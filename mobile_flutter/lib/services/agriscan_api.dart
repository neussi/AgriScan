import 'dart:convert';
import 'dart:io';

import 'package:http/http.dart' as http;

import '../config/api_config.dart';

class AgriScanApi {
  final String baseUrl;

  AgriScanApi({this.baseUrl = ApiConfig.baseUrl});

  Future<Map<String, dynamic>> diagnoseLeaf(File imageFile) async {
    final uri = Uri.parse('$baseUrl/diagnose');
    final request = http.MultipartRequest('POST', uri)
      ..files.add(await http.MultipartFile.fromPath('file', imageFile.path));

    final streamed = await request.send();
    final body = await streamed.stream.bytesToString();
    final data = jsonDecode(body) as Map<String, dynamic>;
    if (streamed.statusCode != 200) {
      throw Exception(data['detail'] ?? 'Erreur lors du diagnostic.');
    }
    return data;
  }

  Future<Map<String, dynamic>> predictRisk(Map<String, dynamic> payload) async {
    final res = await http.post(
      Uri.parse('$baseUrl/risk/predict'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode(payload),
    );
    final data = jsonDecode(res.body) as Map<String, dynamic>;
    if (res.statusCode != 200) {
      throw Exception(data['detail'] ?? 'Erreur lors de la prediction.');
    }
    return data;
  }

  Future<List<dynamic>> listDiseases({String? culture}) async {
    final q = (culture != null && culture.isNotEmpty)
        ? '?culture=${Uri.encodeComponent(culture)}'
        : '';
    final res = await http.get(Uri.parse('$baseUrl/diseases$q'));
    if (res.statusCode != 200) {
      throw Exception('Impossible de charger les fiches maladies.');
    }
    return jsonDecode(res.body) as List<dynamic>;
  }

  Future<List<dynamic>> listHistory() async {
    final res = await http.get(Uri.parse('$baseUrl/history'));
    if (res.statusCode != 200) {
      throw Exception('Impossible de charger l\'historique.');
    }
    return jsonDecode(res.body) as List<dynamic>;
  }

  Future<void> deleteHistoryItem(int id) async {
    await http.delete(Uri.parse('$baseUrl/history/$id'));
  }

  Future<void> clearHistory() async {
    await http.delete(Uri.parse('$baseUrl/history'));
  }
}
