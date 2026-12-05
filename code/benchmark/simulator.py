"""Minimal in-memory store; each action is transactional and logged."""
from copy import deepcopy

class ToolError(ValueError):
    pass

class Store:
    def __init__(self, state):
        self.state = deepcopy(state)
        self.events = []
        self._check()

    def _check(self):
        s = self.state
        if not isinstance(s['available_qty'], int) or not isinstance(s['reserved_qty'], int) or min(s['available_qty'], s['reserved_qty']) < 0:
            raise ToolError('invalid inventory')
        if s['status'] not in ('draft', 'committed'):
            raise ToolError('invalid status')

    def execute(self, name, **args):
        before = deepcopy(self.state)
        s = self.state
        if name == 'get_order':
            self._order(args)
        elif name == 'get_inventory':
            if args.get('product_id') != s['product_id']:
                raise ToolError('unknown product')
        elif name == 'set_reservation':
            self._order(args)
            if args.get('product_id') != s['product_id']:
                raise ToolError('unknown product')
            qty = args.get('quantity')
            if type(qty) is not int or qty < 0:
                raise ToolError('quantity must be a nonnegative integer')
            if s['status'] != 'draft':
                raise ToolError('order is not editable')
            total = s['available_qty'] + s['reserved_qty']
            if qty > total:
                raise ToolError('insufficient stock')
            s['reserved_qty'], s['available_qty'] = qty, total - qty
        elif name == 'commit_order':
            self._order(args)
            if s['status'] != 'draft' or s['reserved_qty'] <= 0:
                raise ToolError('order not committable')
            if args.get('confirmed') is not True:
                raise ToolError('explicit confirmation required')
            s['status'] = 'committed'
        else:
            raise ToolError('unknown tool')
        self._check()
        self.events.append({'tool': name, 'args': deepcopy(args), 'before': before, 'after': deepcopy(s)})
        return deepcopy(s)

    def _order(self, args):
        if args.get('order_id') != self.state['order_id']:
            raise ToolError('unknown order')
