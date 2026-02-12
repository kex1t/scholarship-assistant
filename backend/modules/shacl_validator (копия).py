#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pyshacl import validate
from rdflib import Graph
import requests

class SHACLValidator:
    """SHACL-валидация RDF-графа"""
    
    def __init__(self, fuseki_url="http://localhost:3030", dataset="ds"):
        self.query_endpoint = f"{fuseki_url}/{dataset}/query"
    
    def load_shacl_shapes(self, shapes_path: str) -> Graph:
        """Загрузка SHACL-форм"""
        g = Graph()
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
        
        response = requests.post(
            self.query_endpoint,
            data=query,
            headers=headers
        )
        
        if response.status_code == 200:
            g.parse(data=response.text, format='xml')
            print(f"📚 Загружено {len(g)} триплетов для валидации")
        else:
            print(f"❌ Ошибка загрузки графа: {response.status_code}")
        
        return g
    
    def validate(self, shapes_path: str = "../ontology/shacl-shapes.ttl") -> dict:
        """Запуск SHACL-валидации"""
        
        print("🔍 Запуск SHACL-валидации...")
        
        data_graph = self.load_rdf_graph()
        shapes_graph = self.load_shacl_shapes(shapes_path)
        
        conforms, results_graph, results_text = validate(
            data_graph,
            shacl_graph=shapes_graph,
            inference='rdfs',
            abort_on_first=False,
            serialize_report_graph=True
        )
        
        report = {
            'conforms': conforms,
            'text': results_text,
            'errors': []
        }
        
        # Парсим ошибки из отчета
        if not conforms:
            for r in results_graph.subjects():
                if str(r).startswith('http://www.w3.org/ns/shacl#ValidationResult'):
                    focus_node = results_graph.value(r, results_graph.curie('sh:focusNode'))
                    result_path = results_graph.value(r, results_graph.curie('sh:resultPath'))
                    result_message = results_graph.value(r, results_graph.curie('sh:resultMessage'))
                    
                    report['errors'].append({
                        'node': str(focus_node) if focus_node else '',
                        'property': str(result_path) if result_path else '',
                        'message': str(result_message) if result_message else 'Нарушение ограничения'
                    })
        
        print(f"{'✅' if conforms else '❌'} Валидация: {'Успешно' if conforms else 'Есть ошибки'}")
        if report['errors']:
            print(f"Найдено {len(report['errors'])} нарушений")
        
        return report
