import random
import re
from research.stream_numbers_panel import panel, family, equation, reserved
from research.stream_arithmetic import facts, derivation, arithmetic, SEED


def test_excluded_from_all_permutations_and_inverses():
    rows=list(panel())
    assert len(rows)==1280
    seen={bytes.fromhex(r['family']) for r in rows}
    assert len(seen)==640
    for group,a,b,address in facts(random.Random(SEED)):
        assert address==family(group,a,b)
        assert address not in seen and not reserved(group,a,b)
    for x,y in zip(rows[::2],rows[1::2]):
        assert x['answer']==y['answer'] and x['family']==y['family']
        assert x['language']=='en' and y['language']=='zh'


def test_calculations_and_long_division():
    for group in ('sum','product'):
        for a,b in [(1,1),(2,2),(1,100),(14,27),(72,84),(278,320),(12,996),(11,101)]:
            for op in (True,False):
                for flip in (True,False):
                    x,s,y,z=equation(group,a,b,op,flip)
                    assert arithmetic(x,s,y)==z
                    result=derivation(x,s,y,False).replace('So ','')
                    assert result.splitlines()[-1].endswith('= '+str(z))
                    for row in result.splitlines():
                        left,right = row.split(' = ')
                        # Only numeric equality syntax from our local generator.
                        def terms(value):
                            parts=re.split(' [×÷+-] ',value)
                            ops=re.findall(' ([×÷+-]) ',value)
                            total=int(parts[0])
                            for op,t in zip(ops,parts[1:]):
                                total=arithmetic(total,{'÷':'/','×':'*'}.get(op,op),int(t))
                            return total
                        assert terms(left)==terms(right)
