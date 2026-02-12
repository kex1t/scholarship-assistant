#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from rdflib import Graph, Namespace
from rdflib.namespace import RDF, RDFS, OWL
from pathlib import Path
from typing import Dict, List, Optional
from SPARQLWrapper import SPARQLWrapper, JSON, GET

class OntologyInfo:
    """Загружает и анализирует OWL-онтологию, предоставляет описание схемы."""

    def __init__(self, ontology_path: Optional[str] = None):
        if ontology_path is None:
            home = Path.home()
            ontology_path = str(home / "scholarship-assistant" / "ontology" / "scholarship-ontology.ttl")
        
        self.g = Graph()
        self.g.parse(ontology_path, format="turtle")
        self.NS = Namespace("http://www.semanticweb.org/scholarship/ontology#")

    def get_classes(self) -> List[Dict]:
        """Возвращает список классов с их label и комментарием."""
        classes = []
        for cls in self.g.subjects(RDF.type, OWL.Class):
            label = self.g.value(cls, RDFS.label)
            comment = self.g.value(cls, RDFS.comment)
            local_name = str(cls).split('#')[-1] if '#' in str(cls) else str(cls).split('/')[-1]
            classes.append({
                'uri': str(cls),
                'local': local_name,
                'label': str(label) if label else local_name,
                'comment': str(comment) if comment else ''
            })
        return classes

    def get_datatype_properties(self) -> List[Dict]:
        """Возвращает список datatype-свойств с domain/range/label."""
        props = []
        for prop in self.g.subjects(RDF.type, OWL.DatatypeProperty):
            domain = self.g.value(prop, RDFS.domain)
            range_ = self.g.value(prop, RDFS.range)
            label = self.g.value(prop, RDFS.label)
            comment = self.g.value(prop, RDFS.comment)
            local_name = str(prop).split('#')[-1] if '#' in str(prop) else str(prop).split('/')[-1]
            props.append({
                'uri': str(prop),
                'local': local_name,
                'domain': str(domain).split('#')[-1] if domain else '',
                'range': str(range_).split('#')[-1] if range_ else '',
                'label': str(label) if label else local_name,
                'comment': str(comment) if comment else ''
            })
        return props

    def get_object_properties(self) -> List[Dict]:
        """Возвращает список object-свойств с domain/range/label."""
        props = []
        for prop in self.g.subjects(RDF.type, OWL.ObjectProperty):
            domain = self.g.value(prop, RDFS.domain)
            range_ = self.g.value(prop, RDFS.range)
            label = self.g.value(prop, RDFS.label)
            comment = self.g.value(prop, RDFS.comment)
            local_name = str(prop).split('#')[-1] if '#' in str(prop) else str(prop).split('/')[-1]
            props.append({
                'uri': str(prop),
                'local': local_name,
                'domain': str(domain).split('#')[-1] if domain else '',
                'range': str(range_).split('#')[-1] if range_ else '',
                'label': str(label) if label else local_name,
                'comment': str(comment) if comment else ''
            })
        return props

    def generate_schema_text(self) -> str:
        """Формирует удобочитаемое текстовое описание онтологии."""
        lines = []
        lines.append("=== ОНТОЛОГИЯ СИСТЕМЫ УПРАВЛЕНИЯ СТИПЕНДИЯМИ ===\n")
        
        classes = self.get_classes()
        lines.append("КЛАССЫ:")
        for c in classes:
            # ИСПРАВЛЕНО: теперь f-строка написана корректно
            comment_part = f" ({c['comment']})" if c['comment'] else ""
            lines.append(f"- :{c['local']} — {c['label']}{comment_part}")
        lines.append("")
        
        dt_props = self.get_datatype_properties()
        lines.append("СВОЙСТВА-ЗНАЧЕНИЯ (Data Properties):")
        for p in dt_props:
            comment_part = f" ({p['comment']})" if p['comment'] else ""
            lines.append(f"- :{p['local']} — {p['label']} | domain: :{p['domain']} | range: {p['range']}{comment_part}")
        lines.append("")
        
        obj_props = self.get_object_properties()
        lines.append("СВЯЗИ (Object Properties):")
        for p in obj_props:
            comment_part = f" ({p['comment']})" if p['comment'] else ""
            lines.append(f"- :{p['local']} — {p['label']} | domain: :{p['domain']} | range: :{p['range']}{comment_part}")
        lines.append("")
        
        lines.append("ПРИМЕЧАНИЕ: Все URI используют префикс : = <http://www.semanticweb.org/scholarship/ontology#>")
        return "\n".join(lines)


def get_sample_data(query_endpoint: str, limit: int = 3) -> str:
    """
    Делает запрос к Fuseki для получения примеров экземпляров классов.
    Возвращает текстовое описание (первые несколько примеров).
    """
    sample_query = """
    PREFIX : <http://www.semanticweb.org/scholarship/ontology#>
    SELECT DISTINCT ?class (SAMPLE(?instance) AS ?example)
    WHERE {
        ?instance a ?class .
    }
    GROUP BY ?class
    LIMIT 10
    """
    try:
        sparql = SPARQLWrapper(query_endpoint)
        sparql.setQuery(sample_query)
        sparql.setReturnFormat(JSON)
        sparql.setMethod(GET)
        results = sparql.query().convert()
        bindings = results['results']['bindings']
        
        if not bindings:
            return "# В хранилище пока нет данных."
        
        lines = ["ПРИМЕРЫ ДАННЫХ ИЗ ХРАНИЛИЩА:"]
        for row in bindings:
            cls = row['class']['value'].split('#')[-1]
            inst = row['example']['value'].split('#')[-1] if '#' in row['example']['value'] else row['example']['value']
            lines.append(f"- Класс :{cls}, пример: {inst}")
        return "\n".join(lines)
    except Exception as e:
        return f"# Не удалось получить примеры данных: {e}"
