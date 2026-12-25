"""A single, independently navigable view of retained component evidence."""
import skia
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, QSignalBlocker
from PySide6.QtGui import QKeySequence, QPainter, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QDialog, QHBoxLayout,
                               QHeaderView, QLabel, QListWidget, QPlainTextEdit, QPushButton,
                               QSplitter, QStackedWidget, QTableView, QVBoxLayout, QWidget)

from ..viewer.component_visualization import prepare_components
from ..viewer.image_viewer import ImageViewer
from ..viewer.zoom_text import format_percent
from .analysis_math import ComponentMath, status
from .cell_inspection import hit_cell, selected_bounds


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
            return self.rows[index.row()][index.column()]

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
        self.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.setWordWrap(False)
        self.setMinimumHeight(64)
        self.setToolTip('Select a row and use Copy for all exact values.')
        self.copy = QShortcut(QKeySequence.StandardKey.Copy, self)
        self.copy.setContext(Qt.WidgetShortcut)
        self.copy.activated.connect(self.copy_row)
        layout.addWidget(self, 1)

    def copy_row(self):
        if self.currentIndex().isValid():
            QApplication.clipboard().setText('\t'.join(self.model().rows[self.currentIndex().row()]))


def text_box(layout, text='', height=None):
    box = QPlainTextEdit()
    box.setReadOnly(True)
    box.setPlainText(text)
    box.setMinimumHeight(44)
    if height:
        box.setMaximumHeight(height)
    layout.addWidget(box)
    return box


class Histogram(QWidget):
    def __init__(self, buckets):
        super().__init__()
        peak = max((n for _, n in buckets), default=0)
        self.heights = tuple(n * 1000 // peak for _, n in buckets) if peak else ()
        self.setFixedHeight(64)
        self.setToolTip('Local assignments by increasing mine count · exact counts below')

    def paintEvent(self, event):
        painter = QPainter(self)
        color = self.palette().highlight()
        for i, height in enumerate(self.heights):
            left = i * self.width() // len(self.heights)
            right = (i + 1) * self.width() // len(self.heights)
            pixels = max(1, height * self.height() // 1000)
            painter.fillRect(left, self.height() - pixels, max(1, right - left - 1), pixels, color)


class Preview(QWidget):
    def __init__(self, data, select):
        super().__init__()
        layout = QVBoxLayout(self)
        self.board = self.overlay = self.names = self.select = None
        self.selected = ()
        self.viewer = ImageViewer(self)
        self.viewer.hide()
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
        self.viewer.magnification_changed.connect(self.update_zoom)
        controls.addWidget(self.zoom_label)
        layout.addLayout(controls)
        layout.addWidget(self.viewer, 1)
        self.viewer.show()
        legend = QLabel('Amber · clues   White outline · selection')
        legend.setWordWrap(True)
        layout.addWidget(legend)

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
        self.overlay.draw(canvas, magnification, dpr, variables=True, clues=True, names=True,
                          opacity=.24, probability_labels=True)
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
        self.board = self.overlay = self.select = self.names = None
        self.selected = ()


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
        text = (f'{context} · Component {self.data.index + 1}\n'
                f'{analysis.mode.value} · {analysis.method.value.replace("_", " ")} · '
                f'Board {status(analysis)} · {analysis.consistency.value}')
        if text != self.header.toPlainText():
            self.header.setPlainText(text)
            self.header.setToolTip(text)

    def build(self, context):
        data = self.data
        self.content = QWidget()
        self.layout_box.addWidget(self.content)
        layout = QVBoxLayout(self.content)
        layout.setContentsMargins(0, 0, 0, 0)
        self.header = text_box(layout)
        self.header.setFixedHeight(3 * self.header.fontMetrics().lineSpacing() + 12)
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
        split.addWidget(center)
        self.preview = Preview(data, self.select_variable)
        split.addWidget(self.preview)
        split.setSizes([155, 555, 385])
        split.setStretchFactor(1, 2)
        split.setStretchFactor(2, 1)
        self.variable = self.constraint = None
        text_box(self.page(), data.overview())
        variables = self.page()
        convention = QLabel('Binary variables · 0 = safe cell   1 = mine · (row, column) from zero')
        convention.setWordWrap(True)
        variables.addWidget(convention)
        headers = ('Name', 'Coordinate', 'Deduction', 'Counted', 'Exact', 'Mine risk', 'Board result')
        self.variable_table = Table(headers, data.variable_rows, variables)
        self.detail = text_box(variables, height=85)
        self.build_constraints()
        deduction = self.page()
        text_box(deduction, data.deduction_summary() + '\nRecorded conclusions only · Full proof history unavailable.', 115)
        self.deduction_table = Table(('Conclusion', 'Coordinate'),
                                     [(f'{data.names[c]} = {data.deduced[c]}', str(c))
                                      for c in data.deduction_cells], deduction)
        counting = self.page()
        summary = data.counting_summary() + '\nAggregate counts retained · Individual assignments unavailable.'
        if not data.buckets:
            summary += '\n' + ('Empty distribution' if data.counts else 'Distribution unavailable')
        text_box(counting, summary, 115)
        counting.addWidget(Histogram(data.buckets))
        self.tally_table = Table(('Mines k', 'N(k)', 'Nₓ(k)'), [], counting)
        self.local = text_box(counting, height=110)
        weighting = self.page()
        text_box(weighting, data.weighting())
        explanation = QLabel('W(k) · Compatible outside placements across other components and unconstrained cells')
        explanation.setWordWrap(True)
        weighting.addWidget(explanation)
        self.weight_table = Table(('Mines k', 'N(k)', 'W(k)', 'N(k) × W(k)'), data.weight_rows, weighting)
        conclusions = self.page()
        self.conclusion_table = Table(headers, data.variable_rows, conclusions)
        self.conclusion = text_box(conclusions)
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
        self.equation_table.setColumnWidth(0, 220)
        self.equation_detail = text_box(layout, height=125)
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
        self.equation_detail.setPlainText(self.equations[mode][index.row()][0] if index.isValid() else '')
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
        for row, values in enumerate(self.data.variable_rows):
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
        rows, local, conclusion = self.data.selected(cell)
        self.tally_table.model().replace(rows)
        self.local.setPlainText(local)
        self.conclusion.setPlainText(conclusion)
        self.detail.setPlainText(' · '.join(self.data.variable_rows[row]) if row >= 0 else 'No variables')
        self.update_highlight()
