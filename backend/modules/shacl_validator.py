#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
from pathlib import Path
from rdflib import Graph, Namespace
from rdflib.namespace import RDF
import requests
from pyshacl import validate

# Определяем пространство имён SHACL (если его нет в rdflib.namespace)
try:
    from rdflib.namespace import SH
except ImportError:
    SH = Namespace('http://www.w3.org/ns/shacl#')


class SHACLValidator:
    """SHACL-валидация RDF-графа"""

    def __init__(self, fuseki_url="http://localhost:3030", dataset="ds"):
        self.query_endpoint = f"{fuseki_url}/{dataset}/query"

    def load_shacl_shapes(self, shapes_path: str = None) -> Graph:
        """Загрузка SHACL-форм с корректным путём по умолчанию"""
        g = Graph()

        if shapes_path is None:
            home_dir = Path.home()
            shapes_path = str(home_dir / "scholarship-assistant" / "ontology" / "shacl-shapes.ttl")

        print(f"📂 Загрузка SHACL-форм из: {shapes_path}")

        if not os.path.exists(shapes_path):
            raise FileNotFoundError(f"SHACL-формы не найдены: {shapes_path}")

        g.parse(shapes_path, format="turtle")
        return g

    def load_rdf_graph(self) -> Graph:
        """Загрузка текущего RDF-графа из Fuseki"""
        g = Graph()

        query = """
        CONSTRUCT { ?s ?p ?o }
        WHERE { ?s ?p ?o }
        LIMIT 10000
        """

        headers = {
            'Content-Type': 'application/sparql-query',
            'Accept': 'application/rdf+xml'
        }

        try:
            response = requests.post(
                self.query_endpoint,
                data=query,
                headers=headers,
                timeout=10
            )

            if response.status_code == 200:
                g.parse(data=response.text, format='xml')
                print(f"📚 Загружено {len(g)} триплетов для валидации")
            else:
                print(f"❌ Ошибка загрузки графа: {response.status_code}")
        except Exception as e:
            print(f"❌ Исключение при загрузке графа: {e}")

        return g

    def validate(self, shapes_path: str = None) -> dict:
        """Запуск SHACL-валидации"""
        print("🔍 Запуск SHACL-валидации...")

        data_graph = self.load_rdf_graph()
        shapes_graph = self.load_shacl_shapes(shapes_path)

        # Важно: serialize_report_graph=False — results_graph будет rdflib.Graph, а не строка
        conforms, results_graph, results_text = validate(
            data_graph,
            shacl_graph=shapes_graph,
            inference='rdfs',
            abort_on_first=False,
            serialize_report_graph=False
        )

        report = {
            'conforms': conforms,
            'text': results_text,
            'errors': []
        }

        # Парсим ошибки из графа результатов (если он существует)
        if not conforms and results_graph is not None and isinstance(results_graph, Graph):
            # Ищем все узлы с типом sh:ValidationResult
            for result in results_graph.subjects(RDF.type, SH.ValidationResult):
                focus_node = results_graph.value(result, SH.focusNode)
                result_path = results_graph.value(result, SH.resultPath)
                result_message = results_graph.value(result, SH.resultMessage)

                report['errors'].append({
                    'node': str(focus_node) if focus_node else '',
                    'property': str(result_path) if result_path else '',
                    'message': str(result_message) if result_message else 'Нарушение ограничения'
                })

        print(f"{'✅' if conforms else '❌'} Валидация: {'Успешно' if conforms else 'Есть ошибки'}")
        if report['errors']:
            print(f"Найдено {len(report['errors'])} нарушений")

        return report
