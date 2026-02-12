#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
from docx import Document
from docx.shared import Pt, Inches
from datetime import datetime
from typing import List, Dict, Any
from pathlib import Path

class DocumentGenerator:
    """Генератор приказов на основе шаблонов и данных из RDF."""

    def __init__(self, templates_dir: str = None):
        if templates_dir is None:
            home = Path.home()
            templates_dir = str(home / "scholarship-assistant" / "templates")
        self.templates_dir = templates_dir
        os.makedirs(self.templates_dir, exist_ok=True)
        self._create_default_template()

    def _create_default_template(self):
        """Создаёт шаблон приказа по умолчанию, если его нет."""
        template_path = os.path.join(self.templates_dir, "order_template.docx")
        if not os.path.exists(template_path):
            doc = Document()
            doc.add_heading('ПРИКАЗ', level=1)
            doc.add_paragraph('№ _____ от __________')
            doc.add_heading('О назначении государственной академической стипендии', level=2)
            doc.add_paragraph('На основании Положения о стипендиальном обеспечении обучающихся ПРИКАЗЫВАЮ:')
            doc.add_paragraph('1. Назначить государственную академическую стипендию следующим студентам:')
            # Здесь будет вставлена таблица
            doc.add_paragraph('2. Контроль за исполнением приказа оставляю за собой.')
            doc.add_paragraph('Проректор по учебной работе _______________')
            doc.save(template_path)
            print(f"✅ Создан шаблон приказа: {template_path}")

    def generate_order(self, students: List[Dict[str, Any]], 
                       order_number: str = None, 
                       order_date: str = None,
                       scholarship_name: str = "Государственная академическая стипендия",
                       amount: float = 2000.0) -> bytes:
        """
        Генерирует приказ на основе списка студентов.
        Возвращает байтовый поток DOCX-файла.
        """
        template_path = os.path.join(self.templates_dir, "order_template.docx")
        doc = Document(template_path)

        # Параметры приказа
        if not order_number:
            order_number = datetime.now().strftime("%Y-%m-%d-01")
        if not order_date:
            order_date = datetime.now().strftime("%d.%m.%Y")

        # Заменяем номер и дату в первом абзаце
        for paragraph in doc.paragraphs:
            if '№' in paragraph.text and 'от' in paragraph.text:
                paragraph.text = f'№ {order_number} от {order_date}'
                break

        # Находим параграф, после которого вставим таблицу
        for i, paragraph in enumerate(doc.paragraphs):
            if 'Назначить' in paragraph.text and 'студентам:' in paragraph.text:
                # Вставляем таблицу после этого параграфа
                table = doc.add_table(rows=1, cols=4)
                table.style = 'Light Grid Accent 1'
                hdr_cells = table.rows[0].cells
                hdr_cells[0].text = 'ФИО'
                hdr_cells[1].text = 'Группа'
                hdr_cells[2].text = 'Курс'
                hdr_cells[3].text = 'Размер стипендии (руб.)'

                for student in students:
                    row_cells = table.add_row().cells
                    row_cells[0].text = student.get('fullName', '')
                    row_cells[1].text = student.get('groupName', '')
                    row_cells[2].text = str(student.get('course', ''))
                    row_cells[3].text = str(student.get('amount', amount))

                # Добавляем пустую строку после таблицы
                doc.add_paragraph()
                break

        # Сохраняем в байтовый поток
        from io import BytesIO
        file_stream = BytesIO()
        doc.save(file_stream)
        file_stream.seek(0)
        return file_stream.getvalue()