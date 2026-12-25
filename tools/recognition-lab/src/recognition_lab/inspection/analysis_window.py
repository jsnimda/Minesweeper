"""A single, independently navigable view of retained component evidence."""
import numpy as np
import skia
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, QSignalBlocker
from PySide6.QtGui import QKeySequence, QPainter, QShortcut, QTextCursor
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QHBoxLayout,
                               QHeaderView, QLabel, QListWidget, QPlainTextEdit, QPushButton,
                               QSplitter, QStackedWidget, QTableView, QTextEdit, QVBoxLayout, QWidget)

from ..viewer.component_visualization import prepare_components
from ..viewer.label_appearance import (ADAPTIVE, DEFAULT_LABEL_APPEARANCE, LabelBackdrop,
                                       normalize_label_appearance)
from ..viewer.image_viewer import ImageViewer
from ..viewer.zoom_text import format_percent
from .analysis_math import ComponentMath, status
from .property_tree import PropertyTree
from .cell_inspection import hit_cell, selected_bounds


def compact_value(value):
    if len(value) > 24 and (value[0].isdigit() or value.startswith('-')):
        return value[:12] + '…' + value[-6:]
    return value


class Rows(QAbstractTableModel):
    def __init__(self, headers, rows, parent):
        super().__init__(parent)
        self.headers = headers
        self.rows = rows

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.headers)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal:
            return self.headers[section]

    def data(self, index, role=Qt.DisplayRole):
        if index.isValid() and role in (Qt.DisplayRole, Qt.ToolTipRole):
            value = self.rows[index.row()][index.column()]
            return compact_value(value) if role == Qt.DisplayRole else value

    def replace(self, rows):
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()


class Table(QTableView):
    def __init__(self, headers, rows, layout):
        super().__init__()
        self.setModel(Rows(headers, rows, self))
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.verticalHeader().hide()
        self.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.horizontalHeader().setStretchLastSection(True)
        self.horizontalHeader().setMinimumSectionSize(42)
        for column, title in enumerate(headers):
            self.setColumnWidth(column, max(60, self.fontMetrics().horizontalAdvance(title) + 25))
        self.verticalHeader().setDefaultSectionSize(self.fontMetrics().height() + 8)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.setWordWrap(False)
        self.setMinimumHeight(64)
        self.setMinimumWidth(0)
        self.setToolTip('Select a row and use Copy for all exact values.')
        self.copy = QShortcut(QKeySequence.StandardKey.Copy, self)
        self.copy.setContext(Qt.WidgetShortcut)
        self.copy.activated.connect(self.copy_row)
        layout.addWidget(self, 1)

    def copy_row(self):
        if self.currentIndex().isValid():
            QApplication.clipboard().setText('\t'.join(self.model().rows[self.currentIndex().row()]))


class Properties(PropertyTree):
    def __init__(self, layout, sections=(), stretch=1):
        super().__init__()
        self.setHeaderHidden(True)
        self.setTextElideMode(Qt.ElideRight)
        self.setColumnWidth(0, 155)
        self.header().setStretchLastSection(True)
        self.setMinimumHeight(65)
        self.setMinimumWidth(0)
        layout.addWidget(self, stretch)
        self.populate(sections)

    @staticmethod
    def set_value(item, value):
        if item.data(1, Qt.UserRole) != value:
            PropertyTree.set_value(item, value)
            item.setText(1, compact_value(value))

    def populate(self, sections):
        if len(sections) == 1 and not sections[0][0]:
            rows = sections[0][1]
            if self.topLevelItemCount() == len(rows) and all(
                    self.topLevelItem(i).text(0) == label for i, (label, _) in enumerate(rows)):
                for i, (_, value) in enumerate(rows):
                    self.set_value(self.topLevelItem(i), value)
                return
        self.clear()
        self.setRootIsDecorated(any(title for title, _ in sections))
        for title, rows in sections:
            parent = self.invisibleRootItem()
            if title:
                parent = self.add_property(parent, title, '')
                parent.setFirstColumnSpanned(True)
                font = parent.font(0)
                font.setBold(True)
                parent.setFont(0, font)
            for label, value in rows:
                self.add_property(parent, label, value)
        self.expandAll()

    def toPlainText(self):
        return '\n'.join(self.topLevelItem(i).data(1, Qt.UserRole) for i in range(self.topLevelItemCount()))


def stage_summary(layout, rows):
    label = QLabel('   ·   '.join(f'{key} {value}' for key, value in rows))
    label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    label.setWordWrap(True)
    layout.addWidget(label)


class Histogram(QWidget):
    def __init__(self, buckets):
        super().__init__()
        peak = max((n for _, n in buckets), default=0)
        self.heights = tuple(n * 1000 // peak for _, n in buckets) if peak else ()
        self.peak = peak
        self.positive = tuple(n > 0 for _, n in buckets)
        self.keys = tuple(str(k) for k, _ in buckets)
        self.setFixedHeight(70 + 2 * self.fontMetrics().height())
        self.setToolTip('Local assignments by increasing mine count · exact counts below')

    def paintEvent(self, event):
        painter = QPainter(self)
        color = self.palette().highlight()
        line = self.fontMetrics().height()
        bottom = self.height() - 2 * line
        title = 'Satisfying assignments N(k)'
        if not self.keys:
            title += ' · No buckets'
        elif not self.peak:
            title += ' · Zero assignments'
        elif self.peak >= 10**9:
            title += ' · Relative to peak'
        painter.drawText(0, 0, self.width(), line, Qt.AlignCenter, title)

        if not self.keys or not self.width():
            return
        tick = '100%' if self.peak >= 10**9 else str(self.peak)
        margin = self.fontMetrics().horizontalAdvance(tick) + 8
        if self.peak:
            painter.drawText(0, line, margin, line, Qt.AlignLeft, tick)
        painter.drawText(0, bottom - line, margin, line, Qt.AlignLeft, '0')
        slot = max(1, self.width() - margin) / len(self.keys)
        stride = max(1, int(max(self.fontMetrics().horizontalAdvance(k) for k in self.keys) / slot) + 1)
        height = bottom - line
        marker = False
        for i, key in enumerate(self.keys):
            left, right = margin + round(i * slot), margin + round((i + 1) * slot)
            pixels = self.heights[i] * height // 1000 if self.peak else 0
            if pixels:
                painter.fillRect(left, bottom - pixels, max(1, right - left - 1), pixels, color)
            elif self.positive[i]:
                painter.fillRect(left, bottom - 1, max(1, right - left - 1), 1, self.palette().text())
                marker = True
            if i % stride == 0:
                center = (left + right) // 2
                width = self.fontMetrics().horizontalAdvance(key)
                painter.drawText(min(self.width() - width, center - width // 2), bottom, width, line, Qt.AlignCenter, key)
        axis = 'Mines k · 1 px marker = positive below scale' if marker else 'Mines in component k'
        painter.drawText(0, bottom + line, self.width(), line, Qt.AlignCenter, axis)


class Preview(QWidget):
    def __init__(self, data, select):
        super().__init__()
        layout = QVBoxLayout(self)
        self.board = self.overlay = self.names = self.select = None
        self.selected = ()
        self.label_appearance = DEFAULT_LABEL_APPEARANCE
        self.source_pixels = None
        self.viewer = ImageViewer(self)
        self.viewer.hide()
        self.viewer.set_minimap_enabled(False)
        self.probabilities = {data.names[c]: p for c, p in data.published.items() if p is not None}
        cell = data.evidence.cell
        source = getattr(cell, 'source', None)
        board = getattr(cell, 'board', None)
        if source is None or board is None or not hasattr(board, 'x_edges') or not hasattr(board, 'y_edges'):
            layout.addWidget(QLabel('Recorded image or geometry unavailable.'))
            return
        self.board = board
        self.names = data.names
        self.overlay = prepare_components(data.evidence, data.index)
        rects = [rect for rect, _, _ in self.overlay.variables] + list(self.overlay.clues)
        if not rects:
            layout.addWidget(QLabel('Component geometry unavailable.'))
            return
        if getattr(source, 'image', None) is None:
            layout.addWidget(QLabel('Recorded image unavailable.'))
            return
        self.source_pixels = np.asarray(source.image)
        self.viewer.set_image(source.image)
        width, height = self.viewer.image_size
        self.bounds = (max(0, min(r.left() for r in rects)), max(0, min(r.top() for r in rects)),
                       min(width, max(r.right() for r in rects)), min(height, max(r.bottom() for r in rects)))
        if self.bounds[0] >= self.bounds[2] or self.bounds[1] >= self.bounds[3]:
            self.viewer.set_image(None)
            layout.addWidget(QLabel('Component outside recorded image.'))
            return
        self.viewer.set_visualization(self.draw)
        self.viewer.clicked.connect(self.clicked)
        self.select = select
        controls = QHBoxLayout()
        for label, action in [('−', self.zoom_out), ('+', self.zoom_in), ('Fit component', self.fit)]:
            button = QPushButton(label)
            button.setAutoDefault(False)
            button.clicked.connect(action)
            controls.addWidget(button)
        self.zoom_label = QLabel()
        self.zoom_label.setFixedWidth(self.zoom_label.fontMetrics().horizontalAdvance('10000.00%'))
        self.viewer.magnification_changed.connect(self.update_zoom)
        controls.addWidget(self.zoom_label)
        self.minimap = QCheckBox('Minimap')
        self.minimap.toggled.connect(self.viewer.set_minimap_enabled)
        controls.addWidget(self.minimap)
        layout.addLayout(controls)
        options = QHBoxLayout()
        options.setSpacing(4)
        self.variable_names = QCheckBox('Variable names')
        self.probability_labels = QCheckBox('Probability labels')
        self.probability_colors = QCheckBox('Probability colors')
        for check in (self.variable_names, self.probability_labels, self.probability_colors):
            options.addWidget(check)
            check.setToolTip(check.text())
            check.toggled.connect(self.viewer.update)
        self.variable_names.setText('Names')
        self.probability_labels.setText('Risk labels')
        self.probability_colors.setText('Risk colors')
        self.variable_names.setChecked(True)
        self.probability_labels.setChecked(True)
        layout.addLayout(options)
        layout.addWidget(self.viewer, 1)
        self.viewer.show()
        legend = QLabel('Component · outline   Amber · clues   White · selection')
        legend.setWordWrap(True)
        layout.addWidget(legend)
        self.risk_legend = QLabel('Green · safe   Yellow → orange → red · risk')
        self.risk_legend.setFixedHeight(self.risk_legend.fontMetrics().height())
        self.risk_legend.setToolTip(self.risk_legend.text())
        policy = self.risk_legend.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.risk_legend.setSizePolicy(policy)
        self.risk_legend.hide()
        self.probability_colors.toggled.connect(self.risk_legend.setVisible)
        layout.addWidget(self.risk_legend)

    def set_label_appearance(self, appearance):
        appearance = normalize_label_appearance(appearance)
        if appearance != self.label_appearance:
            self.label_appearance = appearance
            self.viewer.update()

    def update_zoom(self, value):
        self.zoom_label.setText(format_percent(value))

    def zoom_in(self):
        self.viewer.zoom_by(1.2)

    def zoom_out(self):
        self.viewer.zoom_by(1 / 1.2)

    def fit(self):
        if self.viewer.image is not None:
            self.viewer.fit_region(self.bounds)

    def clicked(self, point):
        x, y = self.viewer.transform.to_image(*point)
        width, height = self.viewer.image_size
        if 0 <= x < width and 0 <= y < height:
            cell = hit_cell(self.board, x, y)
            if cell in self.names:
                self.select(cell)

    def highlight(self, cells):
        self.selected = tuple(cells)
        self.viewer.update()

    def draw(self, canvas, magnification, dpr):
        canvas.clipRect(skia.Rect.MakeWH(*self.viewer.image_size))
        backdrop = (LabelBackdrop(self.source_pixels)
                    if self.label_appearance == ADAPTIVE and self.source_pixels is not None else None)
        self.overlay.draw(canvas, magnification, dpr, variables=True, clues=True,
                          names=self.variable_names.isChecked(), opacity=.24,
                          probability_labels=self.probability_labels.isChecked(),
                          probability_colors=self.probability_colors.isChecked(), probabilities=self.probabilities,
                          appearance=self.label_appearance, backdrop=backdrop)
        for cell in self.selected:
            bounds = selected_bounds(self.board, cell)
            if bounds is None:
                continue
            rect = skia.Rect.MakeLTRB(*bounds)
            scale = min(dpr / magnification, rect.width() / 10, rect.height() / 10)
            for color, width in [(0xff171717, 4), (0xffffffff, 2)]:
                paint = skia.Paint(Color=color, Style=skia.Paint.kStroke_Style, StrokeWidth=width * scale)
                canvas.drawRect(rect.makeInset(2 * scale, 2 * scale), paint)

    def release(self):
        self.viewer.set_image(None)
        self.probabilities.clear()
        self.board = self.overlay = self.select = self.names = None
        self.selected = ()
        self.source_pixels = None


class AnalysisWindow(QDialog):
    titles = ('Overview', 'Variables', 'Constraints', 'Deduction', 'Model counting',
              'Global weighting', 'Conclusions')

    def __init__(self, parent):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle('Mathematical analysis')
        self.resize(1120, 650)
        self.layout_box = QVBoxLayout(self)
        self.data = self.content = None
        self.history = False
        self.label_appearance = DEFAULT_LABEL_APPEARANCE

    def open_component(self, evidence, index, context, history):
        if self.data and self.data.evidence is evidence and self.data.index == index:
            self.history = history
            self.update_context(context)
            if self.isMinimized():
                self.showNormal()
            else:
                self.show()
        else:
            self.release()
            self.data = ComponentMath(evidence, index)
            self.history = history
            self.build(context)
            self.show()
            self.layout_box.activate()
            self.preview.fit()
        self.raise_()
        self.activateWindow()

    def set_label_appearance(self, appearance):
        appearance = normalize_label_appearance(appearance)
        self.label_appearance = appearance
        preview = getattr(self, 'preview', None)
        if preview is not None:
            preview.set_label_appearance(appearance)

    def release(self):
        if self.content is None:
            return
        self.preview.release()
        for table in self.content.findChildren(Table):
            table.model().replace([])
        self.content.hide()
        self.layout_box.removeWidget(self.content)
        self.content.deleteLater()
        self.data = self.content = self.preview = None
        self.clue_detail = None
        self.constraints = self.variable = self.constraint = self.equations = None
        self.constraint_mode = self.constraint_note = self.equation_table = self.equation_detail = None
        self.variable_table = self.conclusion_table = self.deduction_table = None
        self.tally_table = self.weight_table = self.selector = self.navigation = None
        self.stack = self.local = self.conclusion = self.detail = self.header = None
        self.history = False

    def closeEvent(self, event):
        self.release()
        super().closeEvent(event)

    def reject(self):
        self.release()
        super().reject()

    def page(self):
        page = QWidget()
        self.stack.addWidget(page)
        return QVBoxLayout(page)

    def update_context(self, context):
        analysis = self.data.evidence.analysis
        component = f'Component {self.data.index + 1}'
        method = self.data.provenance
        outcome = f'Board {status(analysis)} · {analysis.consistency.value}'
        text = f'{context} · {component}\n{analysis.mode.value} · {method} · {outcome}'
        if text != self.header.toPlainText():
            self.header.setPlainText(text)
            cursor = self.header.textCursor()
            cursor.movePosition(QTextCursor.Start)
            self.header.setTextCursor(cursor)
        self.header.setToolTip(text)

    def resize_header(self, minimum, maximum):
        extra = self.header.horizontalScrollBar().sizeHint().height() if maximum > minimum else 0
        self.header.setFixedHeight(2 * self.header.fontMetrics().lineSpacing() + 12 + extra)

    def build(self, context):
        data = self.data
        self.content = QWidget()
        self.layout_box.addWidget(self.content)
        layout = QVBoxLayout(self.content)
        layout.setContentsMargins(0, 0, 0, 0)
        self.header = QTextEdit()
        self.header.setReadOnly(True)
        self.header.setFrameShape(QTextEdit.NoFrame)
        self.header.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.header.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.header.setLineWrapMode(QTextEdit.NoWrap)
        layout.addWidget(self.header)
        self.header.setFixedHeight(2 * self.header.fontMetrics().lineSpacing() + 12)
        self.header.horizontalScrollBar().rangeChanged.connect(self.resize_header)
        self.update_context(context)
        split = QSplitter()
        layout.addWidget(split, 1)
        self.navigation = QListWidget()
        self.navigation.addItems(self.titles)
        split.addWidget(self.navigation)
        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 0, 0)
        self.selector = QComboBox()
        policy = self.selector.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.selector.setSizePolicy(policy)
        self.selector.setEditable(True)
        self.selector.setToolTip('Enter a variable name or (row, column) and press Return')
        self.selector.setInsertPolicy(QComboBox.NoInsert)
        self.selector.setCompleter(None)
        self.selector.setMaxVisibleItems(12)
        self.selector.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.selector.addItems([f'{data.names[c]}  {c}' for c in data.cells])
        self.selector.activated.connect(self.select_row)
        self.selector.lineEdit().returnPressed.connect(self.find_variable)
        center_layout.addWidget(self.selector)
        self.stack = QStackedWidget()
        center_layout.addWidget(self.stack)
        center.setMinimumWidth(340)
        split.addWidget(center)
        self.preview = Preview(data, self.select_variable)
        self.preview.set_label_appearance(self.label_appearance)
        self.preview.setMinimumWidth(285)
        split.addWidget(self.preview)
        split.setSizes([155, 555, 385])
        split.setStretchFactor(1, 2)
        split.setStretchFactor(2, 1)
        self.variable = self.constraint = None
        Properties(self.page(), data.overview_properties())
        variables = self.page()
        convention = QLabel('Binary variables · 0 = safe cell   1 = mine · (row, column) from zero')
        convention.setWordWrap(True)
        variables.addWidget(convention)
        headers = ('Name', 'Coordinate', 'Published', 'Board result')
        self.variable_table = Table(headers, data.primary_rows, variables)
        self.detail = Properties(variables, stretch=2)
        self.build_constraints()
        deduction = self.page()
        deduction_rows, counting_rows = data.stages()
        stage_summary(deduction, deduction_rows)
        self.deduction_table = Table(('Conclusion', 'Coordinate'),
                                     [(f'{data.names[c]} = {data.deduced[c]}', str(c))
                                      for c in data.deduction_cells], deduction)
        counting = self.page()
        stage_summary(counting, [(key, value) for key, value in counting_rows if key != 'Assignments'])
        counting.addWidget(Histogram(data.buckets))
        self.tally_table = Table(('Mines k', 'N(k)', 'Nₓ(k)'), [], counting)
        self.local = Properties(counting, stretch=2)
        weighting = self.page()
        Properties(weighting, data.weighting_properties(), stretch=2)
        explanation = QLabel('W(k) · compatible placements outside this component')
        explanation.setWordWrap(True)
        weighting.addWidget(explanation)
        self.weight_table = Table(('Mines k', 'N(k)', 'W(k)', 'N(k) W(k)', 'Share', 'N(k) W(k) / Z'),
                                  data.contributions, weighting)
        conclusions = self.page()
        self.conclusion_table = Table(headers, data.primary_rows, conclusions)
        self.conclusion = Properties(conclusions, stretch=2)
        for table in (self.variable_table, self.conclusion_table):
            table.selectionModel().currentRowChanged.connect(self.variable_changed)
        self.deduction_table.selectionModel().currentRowChanged.connect(self.deduction_changed)
        self.navigation.currentRowChanged.connect(self.change_page)
        self.navigation.setCurrentRow(0)
        self.select_variable(data.cells[0] if data.cells else None)

    def build_constraints(self):
        layout = self.page()
        self.constraint_mode = QComboBox()
        self.constraint_mode.addItems(['Original constraints', 'Counting constraints'])
        layout.addWidget(self.constraint_mode)
        self.constraint_note = QLabel()
        self.constraint_note.setWordWrap(True)
        layout.addWidget(self.constraint_note)
        self.constraints = (self.data.component.constraints, self.data.count.constraints if self.data.count else ())
        self.equations = [list(self.data.equations(group)) for group in self.constraints]
        self.equation_table = Table(('Equation', 'Origin', 'Clue', 'Required', 'Variables'), [], layout)
        self.equation_table.setColumnWidth(0, 175)
        self.equation_table.setColumnWidth(1, 80)
        self.equation_detail = QPlainTextEdit()
        self.equation_detail.setReadOnly(True)
        self.equation_detail.setMaximumHeight(100)
        layout.addWidget(self.equation_detail)
        self.clue_detail = QLabel()
        self.clue_detail.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.clue_detail.setWordWrap(True)
        layout.addWidget(self.clue_detail)
        self.equation_table.selectionModel().selectionChanged.connect(self.constraint_changed)
        self.constraint_mode.currentIndexChanged.connect(self.change_constraints)
        self.change_constraints(0)

    def change_constraints(self, index):
        note = 'Direct clue origins · Full deduction history unavailable.'
        if index and not self.data.count:
            note = 'Counting not searched · Reduced constraints unavailable.'
        elif not self.constraints[index]:
            note = 'No constraints recorded.'
        self.constraint_note.setText(note)
        self.equation_table.model().replace(self.equations[index])
        self.constraint_changed()

    def constraint_changed(self):
        selected = self.equation_table.selectionModel().selectedRows()
        index = selected[0] if selected else QModelIndex()
        mode = self.constraint_mode.currentIndex()
        self.constraint = self.constraints[mode][index.row()] if index.isValid() else None
        self.equation_detail.clear()
        self.clue_detail.clear()
        if index.isValid():
            equation, origin, clue, required, count = self.equations[mode][index.row()]
            self.equation_detail.setPlainText(equation)
            self.clue_detail.setText(f'Clue {clue} at {origin} · Remaining mines {required} · Variables {count}')
        self.update_highlight()

    def change_page(self, index):
        self.stack.setCurrentIndex(index)
        self.selector.setVisible(index in (1, 4, 6))
        self.update_highlight()

    def update_highlight(self):
        if self.stack.currentIndex() == 2 and self.constraint:
            self.preview.highlight((*self.constraint.cells, self.constraint.clue))
        else:
            self.preview.highlight((self.variable,) if self.variable is not None else ())

    def variable_changed(self, index):
        if self.data is not None and index.isValid():
            self.select_row(index.row())

    def deduction_changed(self, index):
        if index.isValid():
            self.select_variable(self.data.deduction_cells[index.row()])

    def find_variable(self):
        query = self.selector.currentText().strip().upper()
        coordinate = query.replace(' ', '')
        for row, values in enumerate(self.data.primary_rows):
            if query in (values[0], self.selector.itemText(row)) or coordinate == values[1].replace(' ', ''):
                self.select_row(row)
                return
        self.selector.setEditText(self.selector.itemText(self.data.rows.get(self.variable, -1)))

    def select_row(self, row):
        if row >= 0:
            self.select_variable(self.data.cells[row])

    def select_variable(self, cell):
        if cell is not None and cell not in self.data.rows:
            return
        same = self.variable == cell and cell is not None
        self.variable = cell
        row = self.data.rows.get(cell, -1)
        self.selector.setCurrentIndex(row)
        self.selector.setEditText(self.selector.itemText(row))
        for table in (self.variable_table, self.conclusion_table):
            with QSignalBlocker(table.selectionModel()):
                table.selectRow(row)
        with QSignalBlocker(self.deduction_table.selectionModel()):
            if cell in self.data.deduced:
                self.deduction_table.selectRow(self.data.deduction_rows[cell])
            else:
                self.deduction_table.setCurrentIndex(QModelIndex())
        if self.stack.currentIndex() == 2:
            self.equation_table.clearSelection()
            self.equation_table.setCurrentIndex(QModelIndex())
        if same:
            self.update_highlight()
            return
        self.tally_table.model().replace(self.data.tally_rows(cell))
        details, local, conclusions = self.data.selected_properties(cell)
        self.local.populate([('', local)])
        self.conclusion.populate([('', conclusions)])
        self.detail.populate([('', details)])
        if conclusions:
            item = self.conclusion.topLevelItem(0)
            font = item.font(1)
            font.setBold(True)
            font.setPointSizeF(self.font().pointSizeF() * 1.3)
            item.setFont(1, font)
        self.update_highlight()
