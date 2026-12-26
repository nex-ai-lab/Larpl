use super::{Bin, Const, Module, Op, V};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CbufferRow {
    pub(crate) space: Option<u32>,
    pub(crate) literal: Option<u32>,
    pub(crate) feeds_a_row: bool,
}

impl Module {
    fn dx_call_of(&self, v: V) -> Option<(&str, &[V])> {
        let V::Inst(i) = v else { return None };
        let Op::Call(f, args) = &self.insts[i as usize].op else { return None };
        Some((self.func_name(*f), args))
    }

    fn int_const_of(&self, v: V) -> Option<i64> {
        let V::Const(c) = v else { return None };
        match self.consts[c as usize].1 {
            Const::Int(x) => Some(x),
            _ => None,
        }
    }

    fn binding_space_of(&self, handle: V) -> Option<u32> {
        let (name, args) = self.dx_call_of(handle)?;
        match name {
            "dx.op.annotateHandle" => self.binding_space_of(*args.get(1)?),
            "dx.op.createHandleFromBinding" => {
                let V::Const(bind) = *args.get(1)? else { return None };
                let Const::Aggregate(fields) = &self.consts[bind as usize].1 else { return None };
                self.int_const_of(V::Const(*fields.get(2)?)).map(|space| space as u32)
            }
            _ => None,
        }
    }

    pub(crate) fn cbuffer_rows(&self) -> Vec<CbufferRow> {
        let loads: Vec<(u32, V, V)> = self
            .blocks
            .iter()
            .flat_map(|b| b.body.iter().copied())
            .filter_map(|i| {
                let (name, args) = self.dx_call_of(V::Inst(i))?;
                if !name.starts_with("dx.op.cbufferLoadLegacy.") {
                    return None;
                }
                Some((i, *args.get(1)?, *args.get(2)?))
            })
            .collect();
        let mut row_sources = Vec::new();
        for &(_, _, row) in &loads {
            if let V::Inst(r) = row {
                row_sources.push(row);
                if let Op::Bin(Bin::Add | Bin::Or, a, b, _) = self.insts[r as usize].op {
                    row_sources.extend([a, b]);
                }
            }
        }
        let feeding: Vec<u32> = row_sources
            .into_iter()
            .filter_map(|v| match v {
                V::Inst(e) => match self.insts[e as usize].op {
                    Op::Extract(V::Inst(load), _) => Some(load),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        loads
            .into_iter()
            .map(|(i, handle, row)| CbufferRow {
                space: self.binding_space_of(handle),
                literal: self.int_const_of(row).map(|r| r as u32),
                feeds_a_row: feeding.contains(&i),
            })
            .collect()
    }
}

mod tests {
    use super::super::{Attr, Bin, Term};
    use super::CbufferRow;
    use crate::emit::shader::Shader;

    fn rows_of(build: impl FnOnce(&mut Shader, usize)) -> Vec<CbufferRow> {
        let mut s = Shader::new(true);
        let b = s.entry;
        build(&mut s, b);
        s.m.terminate(b, Term::Ret);
        s.m.cbuffer_rows()
    }

    #[test]
    fn a_literal_row_is_reported_with_its_binding_space() {
        let rows = rows_of(|s, b| {
            let h = s.flat_table_handle(1, 40);
            let row = s.m.i32(9);
            s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[h, row]);
        });
        assert_eq!(rows, [CbufferRow { space: Some(3), literal: Some(9), feeds_a_row: false }]);
    }

    #[test]
    fn a_row_past_a_loaded_zero_is_computed_and_marks_the_zero_load() {
        let rows = rows_of(|s, b| {
            let user = s.user_data_handle();
            let flat = s.flat_table_handle(1, 40);
            let first = s.m.i32(0);
            let words = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[user, first]);
            let zero = s.m.extract(b, words, 1);
            let k = s.m.i32(9);
            let row = s.m.bin(b, Bin::Add, k, zero);
            s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[flat, row]);
        });
        assert_eq!(
            rows,
            [
                CbufferRow { space: Some(0), literal: Some(0), feeds_a_row: true },
                CbufferRow { space: Some(3), literal: None, feeds_a_row: false },
            ]
        );
    }

    #[test]
    fn a_heap_handle_has_no_binding_space() {
        let rows = rows_of(|s, b| {
            let index = s.m.i32(7);
            let no = s.m.bool(false);
            let h = s.op(b, "createHandleFromHeap", Attr::ReadNone, s.t.handle, 218, &[index, no, no]);
            let row = s.m.i32(2);
            s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[h, row]);
        });
        assert_eq!(rows, [CbufferRow { space: None, literal: Some(2), feeds_a_row: false }]);
    }
}
