(function(){"use strict";function Qt(t){const r=atob(t),e=new Uint8Array(r.length);for(let a=0;a<r.length;a++)e[a]=r.charCodeAt(a);return new Float32Array(e.buffer)}function Jt(t){const r=new Uint8Array(t.buffer,t.byteOffset,t.byteLength);let e="";const a=32768;for(let s=0;s<r.length;s+=a)e+=String.fromCharCode(...r.subarray(s,s+a));return btoa(e)}function Zt(t){const r=(t&32768)>>15,e=(t&31744)>>10,a=t&1023;return e===0?(r?-1:1)*Math.pow(2,-14)*(a/1024):e===31?a?NaN:r?-1/0:1/0:(r?-1:1)*Math.pow(2,e-15)*(1+a/1024)}async function jt(t,r){const[e,a]=await Promise.all([fetch(r).then(o=>o.json()),fetch(t).then(o=>o.arrayBuffer())]);let s;if(e.dtype==="float16"){const o=new Uint16Array(a);s=new Float32Array(o.length);for(let l=0;l<o.length;l++)s[l]=Zt(o[l])}else s=new Float32Array(a);const c=new Map;for(const o of e.tensors)c.set(o.name,s.subarray(o.offset,o.offset+o.count));return{tensors:c,modesX:e.meta.modes_x,modesT:e.meta.modes_t,width:e.meta.width,nLayers:e.meta.n_layers,tPadFrac:e.meta.t_pad_frac}}function Rt(t){const r=t/Math.SQRT2,e=Math.abs(r),a=1/(1+.3275911*e),s=1-((((1.061405429*a-1.453152027)*a+1.421413741)*a-.284496736)*a+.254829592)*a*Math.exp(-e*e),c=r>=0?s:-s;return .5*t*(1+c)}const Xt=new Map;function tr(t,r,e,a){const s=`${t}|${r}|${e}|${a}`,c=Xt.get(s);if(c)return c;const o=Math.min(e,t>>1),l=Math.min(a,(r>>1)+1),i=2*o,u=new Float32Array(l*r),f=new Float32Array(l*r);for(let M=0;M<l;M++)for(let v=0;v<r;v++){const k=-2*Math.PI*M*v/r;u[M*r+v]=Math.cos(k),f[M*r+v]=Math.sin(k)}const n=new Int32Array(i);for(let M=0;M<o;M++)n[M]=M,n[o+M]=t-o+M;const d=new Float32Array(i*t),m=new Float32Array(i*t),w=new Float32Array(t*i),h=new Float32Array(t*i);for(let M=0;M<i;M++)for(let v=0;v<t;v++){const k=-2*Math.PI*n[M]*v/t;d[M*t+v]=Math.cos(k),m[M*t+v]=Math.sin(k);const P=2*Math.PI*n[M]*v/t;w[v*i+M]=Math.cos(P)/t,h[v*i+M]=Math.sin(P)/t}const p=new Float32Array(r*l),b=new Float32Array(r*l);for(let M=0;M<r;M++){p[M*l]=1/r;for(let v=1;v<l;v++){const k=2*Math.PI*v*M/r;p[M*l+v]=2*Math.cos(k)/r,b[M*l+v]=-2*Math.sin(k)/r}}const A={nx:t,ntp:r,mx:o,mt:l,KX:i,BtR:u,BtI:f,BxR:d,BxI:m,IBxR:w,IBxI:h,At:p,Bt2:b};return Xt.set(s,A),A}function rr(t,r,e){const a=r.length,s=t.width,c=t.nLayers,o=t.modesX,l=t.modesT,i=t.tensors,u=Math.max(1,Math.round(t.tPadFrac*e)),f=e+u,n=a*f,d=tr(a,f,o,l),{mx:m,mt:w,KX:h,BtR:p,BtI:b,BxR:A,BxI:M,IBxR:v,IBxI:k,At:P,Bt2:y}=d,U=i.get("lift.weight"),j=i.get("lift.bias");let F=new Float32Array(s*n);for(let x=0;x<a;x++){const W=r[x];for(let tt=0;tt<e;tt++){const ct=tt/(e-1),N=x*f+tt;for(let q=0;q<s;q++)F[q*n+N]=U[q*2]*W+U[q*2+1]*ct+j[q]}}const R=new Float32Array(a*w),$=new Float32Array(a*w),C=new Float32Array(s*h*w),Q=new Float32Array(s*h*w),Y=new Float32Array(s*h*w),ot=new Float32Array(s*h*w),S=new Float32Array(a*w),E=new Float32Array(a*w),g=new Float32Array(s*n),J=(x,W,tt,ct)=>((x*s+W)*o+tt)*l+ct;for(let x=0;x<c;x++){const W=i.get(`spectral.${x}.weights1:real`),tt=i.get(`spectral.${x}.weights1:imag`),ct=i.get(`spectral.${x}.weights2:real`),N=i.get(`spectral.${x}.weights2:imag`),q=i.get(`w.${x}.weight`),xt=i.get(`w.${x}.bias`);for(let B=0;B<s;B++){const D=B*n;for(let I=0;I<a;I++){const L=D+I*f;for(let _=0;_<w;_++){let O=0,K=0;const T=_*f;for(let X=0;X<f;X++){const H=F[L+X];O+=H*p[T+X],K+=H*b[T+X]}R[I*w+_]=O,$[I*w+_]=K}}const G=B*h*w;for(let I=0;I<h;I++){const L=I*a;for(let _=0;_<w;_++){let O=0,K=0;for(let T=0;T<a;T++){const X=R[T*w+_],H=$[T*w+_],lt=A[L+T],ut=M[L+T];O+=X*lt-H*ut,K+=X*ut+H*lt}C[G+I*w+_]=O,Q[G+I*w+_]=K}}}Y.fill(0),ot.fill(0);for(let B=0;B<h;B++){const D=B<m?B:B-m,G=B<m?W:ct,I=B<m?tt:N;for(let L=0;L<w;L++){const _=B*w+L;for(let O=0;O<s;O++){let K=0,T=0;for(let X=0;X<s;X++){const H=J(X,O,D,L),lt=C[X*h*w+_],ut=Q[X*h*w+_],Ht=G[H],Vt=I[H];K+=lt*Ht-ut*Vt,T+=lt*Vt+ut*Ht}Y[O*h*w+_]=K,ot[O*h*w+_]=T}}}for(let B=0;B<s;B++){const D=B*h*w;for(let I=0;I<a;I++){const L=I*h;for(let _=0;_<w;_++){let O=0,K=0;for(let T=0;T<h;T++){const X=Y[D+T*w+_],H=ot[D+T*w+_],lt=v[L+T],ut=k[L+T];O+=X*lt-H*ut,K+=X*ut+H*lt}S[I*w+_]=O,E[I*w+_]=K}}const G=B*n;for(let I=0;I<a;I++){const L=I*w,_=G+I*f;for(let O=0;O<f;O++){let K=0;const T=O*w;for(let X=0;X<w;X++)K+=P[T+X]*S[L+X]+y[T+X]*E[L+X];g[_+O]=K}}}const rt=new Float32Array(s*n);for(let B=0;B<s;B++){const D=B*n,G=xt[B];for(let I=0;I<n;I++)rt[D+I]=G}for(let B=0;B<s;B++){const D=B*n;for(let G=0;G<s;G++){const I=q[G*s+B];if(I===0)continue;const L=G*n;for(let _=0;_<n;_++)rt[L+_]+=I*F[D+_]}}for(let B=0;B<s;B++){const D=B*n;for(let G=0;G<n;G++)rt[D+G]=Rt(g[D+G]+rt[D+G])}F=rt}const it=i.get("proj1.weight"),z=i.get("proj1.bias"),yt=i.get("proj2.weight"),Z=i.get("proj2.bias"),wt=new Float64Array(e*a),dt=new Float32Array(128);for(let x=0;x<a;x++)for(let W=0;W<e;W++){const tt=x*f+W;for(let N=0;N<128;N++){let q=z[N];const xt=N*s;for(let rt=0;rt<s;rt++)q+=it[xt+rt]*F[rt*n+tt];dt[N]=Rt(q)}let ct=Z[0];for(let N=0;N<128;N++)ct+=yt[N]*dt[N];wt[W*a+x]=ct}return wt}const kt=new Map;function Tt(t){let r=kt.get(t);if(r)return r;const e=new Uint32Array(t);for(let o=0,l=0;o<t;o++){e[o]=l;let i=t>>1;for(;l&i;i>>=1)l^=i;l^=i}const a=t>>1,s=new Float64Array(a),c=new Float64Array(a);for(let o=0;o<a;o++){const l=-2*Math.PI*o/t;s[o]=Math.cos(l),c[o]=Math.sin(l)}return r={n:t,rev:e,cos:s,sin:c},kt.set(t,r),r}const er=t=>t>0&&(t&t-1)===0;function bt(t,r,e,a){const s=a.n,c=a.rev;for(let o=0;o<s;o++){const l=c[o];if(o<l){let i=t[o];t[o]=t[l],t[l]=i,i=r[o],r[o]=r[l],r[l]=i}}for(let o=2;o<=s;o<<=1){const l=s/o,i=o>>1;for(let u=0;u<s;u+=o)for(let f=0;f<i;f++){const n=f*l,d=a.cos[n],m=e?-a.sin[n]:a.sin[n],w=u+f,h=w+i,p=t[h]*d-r[h]*m,b=t[h]*m+r[h]*d;t[h]=t[w]-p,r[h]=r[w]-b,t[w]+=p,r[w]+=b}}if(e)for(let o=0;o<s;o++)t[o]/=s,r[o]/=s}const Wt=new Map;function or(t){let r=Wt.get(t);if(r)return r;let e=1;for(;e<2*t-1;)e<<=1;const a=Tt(e),s=new Float64Array(t),c=new Float64Array(t),o=new Float64Array(e),l=new Float64Array(e);for(let i=0;i<t;i++){const u=Math.PI*(i*i%(2*t))/t;s[i]=Math.cos(u),c[i]=-Math.sin(u),o[i]=Math.cos(u),l[i]=Math.sin(u),i>0&&(o[e-i]=o[i],l[e-i]=l[i])}return bt(o,l,!1,a),r={n:t,m:e,cr:s,ci:c,Br:o,Bi:l,mp:a},Wt.set(t,r),r}function St(t,r){const{n:e,m:a,cr:s,ci:c,Br:o,Bi:l,mp:i}=or(t.length),u=new Float64Array(a),f=new Float64Array(a);for(let n=0;n<e;n++)u[n]=t[n]*s[n]-r[n]*c[n],f[n]=t[n]*c[n]+r[n]*s[n];bt(u,f,!1,i);for(let n=0;n<a;n++){const d=u[n]*o[n]-f[n]*l[n],m=u[n]*l[n]+f[n]*o[n];u[n]=d,f[n]=m}bt(u,f,!0,i);for(let n=0;n<e;n++)t[n]=s[n]*u[n]-c[n]*f[n],r[n]=s[n]*f[n]+c[n]*u[n]}function Gt(t,r,e){const a=t.length;if(!(a<=1)){if(er(a)){bt(t,r,e,Tt(a));return}if(!e){St(t,r);return}for(let s=0;s<a;s++)r[s]=-r[s];St(t,r);for(let s=0;s<a;s++)t[s]/=a,r[s]=-r[s]/a}}function ft(t){const r=t.length,e=Float64Array.from(t),a=new Float64Array(r);Gt(e,a,!1);const s=(r>>1)+1;return{re:e.slice(0,s),im:a.slice(0,s)}}function pt(t,r,e){const a=new Float64Array(e),s=new Float64Array(e),c=e>>1;for(let o=0;o<=c;o++)a[o]=t[o],s[o]=r[o];for(let o=c+1;o<e;o++)a[o]=t[e-o],s[o]=-r[e-o];return Gt(a,s,!0),a}const ar=1/Math.PI;function nr(t){const r=new Float64Array(t);for(let e=0;e<t;e++)r[e]=-1+2*e/t;return r}function Ot(t,r,e,a){const s=(e>>1)+1,c=new Float64Array(r*e),o=new Float64Array(e);for(let l=0;l<r;l++){for(let n=0;n<e;n++)o[n]=t[l*e+n];const{re:i,im:u}=ft(o);for(let n=0;n<s;n++){const d=Math.PI*n;if(a===1){const m=-u[n]*d,w=i[n]*d;i[n]=m,u[n]=w}else{const m=d*d;i[n]=-m*i[n],u[n]=-m*u[n]}}const f=pt(i,u,e);for(let n=0;n<e;n++)c[l*e+n]=f[n]}return c}function sr(t,r,e,a){const s=new Float64Array(r*e),c=a[1]-a[0];for(let o=0;o<e;o++)for(let l=0;l<r;l++){let i;l===0?i=(-3*t[0*e+o]+4*t[1*e+o]-t[2*e+o])/(2*c):l===r-1?i=(3*t[(r-1)*e+o]-4*t[(r-2)*e+o]+t[(r-3)*e+o])/(2*c):i=(t[(l+1)*e+o]-t[(l-1)*e+o])/(2*c),s[l*e+o]=i}return s}function $t(t,r,e,a,s){const c=Ot(t,r,e,1),o=Ot(t,r,e,2),l=sr(t,r,e,a);let i=0;const u=r*e;for(let f=0;f<u;f++){const n=l[f]+t[f]*c[f]-s*o[f];i+=n*n}return Math.sqrt(i/u)}function ir(t,r){let e=0,a=0;for(let s=0;s<t.length;s++){const c=t[s]-r[s];e+=c*c,a+=r[s]*r[s]}return Math.sqrt(e)/Math.sqrt(a)}function cr(t,r){let e=0;for(let a=0;a<t.length;a++)e=Math.max(e,Math.abs(t[a]-r[a]));return e}function Lt(t,r,e,a){const s=a[1]-a[0],c=new Float64Array(e);for(let l=0;l<e;l++){let i;l===0?i=(t[r+1]-t[r])/s:l===e-1?i=(t[r+e-1]-t[r+e-2])/s:i=(t[r+l+1]-t[r+l-1])/(2*s),c[l]=Math.abs(i)}let o=0;for(let l=1;l<e;l++)c[l]>c[o]&&(o=l);if(o>0&&o<e-1){const l=c[o-1],i=c[o],u=c[o+1],f=l-2*i+u;let n=f!==0?.5*(l-u)/f:0;return n=Math.max(-1,Math.min(1,n)),a[o]+n*s}return a[o]}function lr(t,r,e,a,s,c){let o=0,l=0;for(let i=0;i<a;i++){if(c[i]<=ar)continue;const u=Lt(t,i*s,s,e),f=Lt(r,i*s,s,e);o+=Math.abs(u-f),l++}return l>0?o/l:NaN}function Bt(t,r,e,a,s,c){const o=nr(a),l=$t(t,e,a,s,c),i=$t(r,e,a,s,c);let u=0,f=0,n=0,d=0;for(let m=0;m<e;m++){let w=0,h=0;for(let p=0;p<a;p++){const b=t[m*a+p];w+=b,h+=b*b}w*=2/a,h*=.5*(2/a),m===0&&(n=w),d=Math.max(d,Math.abs(w-n)),m>0&&(u=Math.max(u,h-f)),f=h}return{rel_l2:ir(t,r),linf:cr(t,r),shock_dx:lr(t,r,o,e,a,s),residual:i>0?l/i:l,residual_rms:l,mass_drift:d,energy_increase:u,energy_ok:u<.001}}const Ut=.5,Et=1,ur=.05,Ct=16,fr=.15;function gr(t){let r=0,e=0;for(let d=0;d<t.length;d++)r=Math.max(r,Math.abs(t[d])),e+=t[d];e/=t.length;const{re:a,im:s}=ft(t),c=new Float64Array(a.length);for(let d=0;d<a.length;d++)c[d]=a[d]*a[d]+s[d]*s[d];let o=0;for(let d=1;d<c.length;d++)o+=c[d];let l=0;for(let d=Ct+1;d<c.length;d++)l+=c[d];const i=o>0?l/o:0,u=[];let f=0;r<Ut?(u.push(`peak amplitude ${r.toFixed(2)} < ${Ut} (weaker than training)`),f+=1):r>Et&&(u.push(`peak amplitude ${r.toFixed(2)} > ${Et} (stronger than training)`),f+=1),Math.abs(e)>ur&&(u.push(`nonzero mean ${e>=0?"+":""}${e.toFixed(2)} (training ICs are zero-mean)`),f+=2),i>fr&&(u.push(`${Math.round(i*100)}% of energy above mode ${Ct} (sharper than training)`),f+=1);let n;return f===0?n="IN-DISTRIBUTION":f===1?n="NEAR":n="OUT-OF-DISTRIBUTION",u.length===0&&u.push("matches the training distribution (amplitude, zero mean, smooth spectrum)"),{level:n,reasons:u}}const dr=.01/Math.PI,pr=1024;function wr(t){const r=new Float64Array(t);for(let e=0;e<t;e++)r[e]=-1+2*e/t;return r}function mr(t,r,e,a){const s=(e>>1)+1,c=new Float64Array(r*e),o=new Float64Array(e);for(let l=0;l<r;l++){for(let n=0;n<e;n++)o[n]=t[l*e+n];const{re:i,im:u}=ft(o);for(let n=0;n<s;n++){const d=Math.PI*n,m=Math.cos(d*a),w=Math.sin(d*a),h=i[n]*m+u[n]*w,p=-i[n]*w+u[n]*m;i[n]=h,u[n]=p}const f=pt(i,u,e);for(let n=0;n<e;n++)c[l*e+n]=f[n]}return c}function hr(t,r,e,a,s){const c=new Float64Array(r*e),o=new Float64Array(e),l=(e>>1)+1;for(let i=0;i<r;i++){for(let m=0;m<e;m++)o[m]=t[i*e+m];const{re:u,im:f}=ft(o),n=s*a[i];for(let m=0;m<l;m++){const w=Math.PI*m,h=Math.cos(w*n),p=Math.sin(w*n),b=u[m]*h+f[m]*p,A=-u[m]*p+f[m]*h;u[m]=b,f[m]=A}const d=pt(u,f,e);for(let m=0;m<e;m++)c[i*e+m]=d[m]+s}return c}function yr(t,r,e,a){const s=wr(t),c=new Float64Array(r*t);for(let o=0;o<r;o++){const l=o/(r-1),i=a*Math.exp(-e*Math.PI*Math.PI*l);for(let u=0;u<t;u++)c[o*t+u]=i*Math.sin(Math.PI*s[u])}return c}function br(t,r){const e=t.length;if(r===e)return Float64Array.from(t);const{re:a,im:s}=ft(t),c=(r>>1)+1,o=new Float64Array(c),l=new Float64Array(c),i=Math.min(a.length,c),u=r/e;for(let f=0;f<i;f++)o[f]=a[f]*u,l[f]=s[f]*u;return pt(o,l,r)}function Mr(t,r){const e=Math.max(4/r,t,256),a=1<<Math.ceil(Math.log2(e));return Math.min(a,pr)}function vr(t,r){const a=.9/(1.2*(Math.PI*Math.floor(2*Math.floor(t/2)/3))),s=r-1;return 1/(Math.ceil(1/a/s)*s)}const gt=(t,r)=>[t[0]*r[0]-t[1]*r[1],t[0]*r[1]+t[1]*r[0]],mt=(t,r)=>[t[0]+r[0],t[1]+r[1]],at=(t,r)=>[t[0]-r[0],t[1]-r[1]],Mt=(t,r)=>{const e=r[0]*r[0]+r[1]*r[1];return[(t[0]*r[0]+t[1]*r[1])/e,(t[1]*r[0]-t[0]*r[1])/e]},Nt=t=>{const r=Math.exp(t[0]);return[r*Math.cos(t[1]),r*Math.sin(t[1])]},Dt=new Map;function Ar(t,r,e){const a=`${t}|${r}|${e}`,s=Dt.get(a);if(s)return s;const c=(t>>1)+1,o=new Float64Array(c),l=new Float64Array(c),i=new Float64Array(c),u=new Float64Array(c),f=new Float64Array(c),n=new Float64Array(c),d=new Float64Array(c),m=32,w=Math.floor(2*Math.floor(t/2)/3);for(let p=0;p<c;p++){const b=Math.PI*p,A=-r*b*b;o[p]=Math.exp(e*A),l[p]=Math.exp(e*A/2),d[p]=p<w?-.5*b:0;let M=0,v=0,k=0,P=0;for(let y=0;y<m;y++){const U=Math.PI*(y+.5)/m,j=[e*A+Math.cos(U),Math.sin(U)],F=Nt(j),R=Nt([j[0]/2,j[1]/2]),$=gt(j,j),C=gt($,j);M+=Mt(at(R,[1,0]),j)[0];const Q=mt(at([4,0],gt([3,0],j)),$);v+=Mt(mt(at([-4,0],j),gt(F,Q)),C)[0],k+=Mt(mt(mt([2,0],j),gt(F,at(j,[2,0]))),C)[0];const Y=at(at(at([-4,0],gt([3,0],j)),$),[0,0]);P+=Mt(mt(Y,gt(F,at([4,0],j))),C)[0]}i[p]=e*M/m,u[p]=e*v/m,f[p]=e*k/m,n[p]=e*P/m}const h={nf:c,E:o,E2:l,Q:i,f1:u,f2:f,f3:n,gk:d};return Dt.set(a,h),h}function Fr(t,r,e,a){const s=t.length,c=Ar(s,r,a),o=c.nf,l=Math.round(1/a),i=Math.round(l/(e-1)),u=(v,k)=>{const P=pt(v,k,s);for(let F=0;F<s;F++)P[F]=P[F]*P[F];const y=ft(P),U=new Float64Array(o),j=new Float64Array(o);for(let F=0;F<o;F++)U[F]=-c.gk[F]*y.im[F],j[F]=c.gk[F]*y.re[F];return[U,j]};let f=new Float64Array(o),n=new Float64Array(o);{const v=ft(t);f.set(v.re),n.set(v.im)}const d=new Float64Array(e*s);d.set(t,0);let m=1;const{E:w,E2:h,Q:p,f1:b,f2:A,f3:M}=c;for(let v=1;v<=l;v++){const[k,P]=u(f,n),y=new Float64Array(o),U=new Float64Array(o);for(let g=0;g<o;g++)y[g]=h[g]*f[g]+p[g]*k[g],U[g]=h[g]*n[g]+p[g]*P[g];const[j,F]=u(y,U),R=new Float64Array(o),$=new Float64Array(o);for(let g=0;g<o;g++)R[g]=h[g]*f[g]+p[g]*j[g],$[g]=h[g]*n[g]+p[g]*F[g];const[C,Q]=u(R,$),Y=new Float64Array(o),ot=new Float64Array(o);for(let g=0;g<o;g++)Y[g]=h[g]*y[g]+p[g]*(2*C[g]-k[g]),ot[g]=h[g]*U[g]+p[g]*(2*Q[g]-P[g]);const[S,E]=u(Y,ot);for(let g=0;g<o;g++)f[g]=w[g]*f[g]+k[g]*b[g]+2*(j[g]+C[g])*A[g]+S[g]*M[g],n[g]=w[g]*n[g]+P[g]*b[g]+2*(F[g]+Q[g])*A[g]+E[g]*M[g];if(v%i===0&&m<e){const g=pt(f,n,s);d.set(g,m*s),m++}}return d}function Br(t,r,e,a){const s=Mr(e,r),c=br(t,s),o=vr(s,a),l=Fr(c,r,a,o),i=s/e,u=new Float64Array(a*e);for(let f=0;f<a;f++)for(let n=0;n<e;n++)u[f*e+n]=l[f*s+n*i];return u}function Ir(t,r,e,a,s,c,o){const l=r||{},i=new Float64Array(c);for(let u=0;u<c;u++)i[u]=u/(c-1);if(t==="linear")return{field:yr(s,c,a,l.eps??.05),source:"ANALYTIC"};if(Math.abs(a-dr)<1e-12){if(t==="classic")return{field:o.classic,source:"EXACT"};if(t==="shifted")return{field:mr(o.classic,c,s,l.s??.3),source:"SYMMETRY"};if(t==="boosted")return{field:hr(o.classic,c,s,i,l.c??.4),source:"SYMMETRY"};if(t==="heldout")return{field:o.heldout,source:"HELD-OUT"}}return{field:Br(e,a,s,c),source:"SOLVER"}}function _r(t,r,e,a){const s=Math.min(e,t>>1),c=Math.min(a,(r>>1)+1),o=2*s,l=new Float32Array(c*r),i=new Float32Array(c*r);for(let p=0;p<c;p++)for(let b=0;b<r;b++){const A=-2*Math.PI*p*b/r;l[p*r+b]=Math.cos(A),i[p*r+b]=Math.sin(A)}const u=new Int32Array(o);for(let p=0;p<s;p++)u[p]=p,u[s+p]=t-s+p;const f=new Float32Array(o*t),n=new Float32Array(o*t),d=new Float32Array(t*o),m=new Float32Array(t*o);for(let p=0;p<o;p++)for(let b=0;b<t;b++){const A=-2*Math.PI*u[p]*b/t;f[p*t+b]=Math.cos(A),n[p*t+b]=Math.sin(A);const M=2*Math.PI*u[p]*b/t;d[b*o+p]=Math.cos(M)/t,m[b*o+p]=Math.sin(M)/t}const w=new Float32Array(r*c),h=new Float32Array(r*c);for(let p=0;p<r;p++){w[p*c]=1/r;for(let b=1;b<c;b++){const A=2*Math.PI*b*p/r;w[p*c+b]=2*Math.cos(A)/r,h[p*c+b]=-2*Math.sin(A)/r}}return{mx:s,mt:c,KX:o,BtR:l,BtI:i,BxR:f,BxI:n,IBxR:d,IBxI:m,At:w,Bt2:h}}const nt=`
struct U { nx:u32, ntp:u32, nt:u32, W:u32, mx:u32, mt:u32, KX:u32, MX:u32, MT:u32, S:u32 };
@group(0) @binding(0) var<uniform> u: U;
fn gelu(x:f32)->f32 {
  let s = x * 0.70710678118654752;
  let a = abs(s);
  let t = 1.0 / (1.0 + 0.3275911 * a);
  let y = 1.0 - (((((1.061405429*t - 1.453152027)*t + 1.421413741)*t - 0.284496736)*t + 0.254829592) * t * exp(-a*a));
  let erf = select(-y, y, s >= 0.0);
  return 0.5 * x * (1.0 + erf);
}
`,Pr=nt+`
@group(0) @binding(1) var<storage,read> u0: array<f32>;
@group(0) @binding(2) var<storage,read> Lw: array<f32>;
@group(0) @binding(3) var<storage,read> Lb: array<f32>;
@group(0) @binding(4) var<storage,read_write> v: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let idx = g.x; if (idx >= u.W*u.S) { return; }
  let c = idx / u.S; let p = idx % u.S; let i = p / u.ntp; let j = p % u.ntp;
  var val = 0.0;
  if (j < u.nt) { let a = u0[i]; let b = f32(j)/f32(u.nt-1u); val = Lw[c*2u]*a + Lw[c*2u+1u]*b + Lb[c]; }
  v[idx] = val;
}`,xr=nt+`
@group(0) @binding(1) var<storage,read> v: array<f32>;
@group(0) @binding(2) var<storage,read> BtR: array<f32>;
@group(0) @binding(3) var<storage,read> BtI: array<f32>;
@group(0) @binding(4) var<storage,read_write> Mr: array<f32>;
@group(0) @binding(5) var<storage,read_write> Mi: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let idx = g.x; if (idx >= u.W*u.nx*u.mt) { return; }
  let tm = idx % u.mt; let t2 = idx / u.mt; let i = t2 % u.nx; let c = t2 / u.nx;
  let base = c*u.S + i*u.ntp; let bb = tm*u.ntp;
  var re = 0.0; var im = 0.0;
  for (var j=0u; j<u.ntp; j++) { let x = v[base+j]; re += x*BtR[bb+j]; im += x*BtI[bb+j]; }
  Mr[idx] = re; Mi[idx] = im;
}`,jr=nt+`
@group(0) @binding(1) var<storage,read> Mr: array<f32>;
@group(0) @binding(2) var<storage,read> Mi: array<f32>;
@group(0) @binding(3) var<storage,read> BxR: array<f32>;
@group(0) @binding(4) var<storage,read> BxI: array<f32>;
@group(0) @binding(5) var<storage,read_write> Xr: array<f32>;
@group(0) @binding(6) var<storage,read_write> Xi: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let idx = g.x; if (idx >= u.W*u.KX*u.mt) { return; }
  let tm = idx % u.mt; let t2 = idx / u.mt; let p = t2 % u.KX; let c = t2 / u.KX;
  let mcbase = c*u.nx*u.mt; let bb = p*u.nx;
  var re = 0.0; var im = 0.0;
  for (var i=0u; i<u.nx; i++) {
    let mr = Mr[mcbase+i*u.mt+tm]; let mi = Mi[mcbase+i*u.mt+tm];
    let br = BxR[bb+i]; let bi = BxI[bb+i];
    re += mr*br - mi*bi; im += mr*bi + mi*br;
  }
  Xr[idx] = re; Xi[idx] = im;
}`,Rr=nt+`
@group(0) @binding(1) var<storage,read> Xr: array<f32>;
@group(0) @binding(2) var<storage,read> Xi: array<f32>;
@group(0) @binding(3) var<storage,read> W1r: array<f32>;
@group(0) @binding(4) var<storage,read> W1i: array<f32>;
@group(0) @binding(5) var<storage,read> W2r: array<f32>;
@group(0) @binding(6) var<storage,read> W2i: array<f32>;
@group(0) @binding(7) var<storage,read_write> Or: array<f32>;
@group(0) @binding(8) var<storage,read_write> Oi: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let idx = g.x; if (idx >= u.W*u.KX*u.mt) { return; }
  let tm = idx % u.mt; let t2 = idx / u.mt; let p = t2 % u.KX; let o = t2 / u.KX;
  let useW1 = p < u.mx;
  let xm = select(p - u.mx, p, useW1);
  let pt = p*u.mt + tm;
  var re = 0.0; var im = 0.0;
  for (var i=0u; i<u.W; i++) {
    let xr = Xr[i*u.KX*u.mt+pt]; let xi = Xi[i*u.KX*u.mt+pt];
    let w = ((i*u.W+o)*u.MX+xm)*u.MT+tm;
    var wr:f32; var wi:f32;
    if (useW1) { wr = W1r[w]; wi = W1i[w]; } else { wr = W2r[w]; wi = W2i[w]; }
    re += xr*wr - xi*wi; im += xr*wi + xi*wr;
  }
  Or[idx] = re; Oi[idx] = im;
}`,Xr=nt+`
@group(0) @binding(1) var<storage,read> Or: array<f32>;
@group(0) @binding(2) var<storage,read> Oi: array<f32>;
@group(0) @binding(3) var<storage,read> IBxR: array<f32>;
@group(0) @binding(4) var<storage,read> IBxI: array<f32>;
@group(0) @binding(5) var<storage,read_write> Gr: array<f32>;
@group(0) @binding(6) var<storage,read_write> Gi: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let idx = g.x; if (idx >= u.W*u.nx*u.mt) { return; }
  let tm = idx % u.mt; let t2 = idx / u.mt; let i = t2 % u.nx; let o = t2 / u.nx;
  let ocbase = o*u.KX*u.mt; let ib = i*u.KX;
  var re = 0.0; var im = 0.0;
  for (var p=0u; p<u.KX; p++) {
    let orr = Or[ocbase+p*u.mt+tm]; let oi = Oi[ocbase+p*u.mt+tm];
    let br = IBxR[ib+p]; let bi = IBxI[ib+p];
    re += orr*br - oi*bi; im += orr*bi + oi*br;
  }
  Gr[idx] = re; Gi[idx] = im;
}`,kr=nt+`
@group(0) @binding(1) var<storage,read> Gr: array<f32>;
@group(0) @binding(2) var<storage,read> Gi: array<f32>;
@group(0) @binding(3) var<storage,read> At: array<f32>;
@group(0) @binding(4) var<storage,read> Bt2: array<f32>;
@group(0) @binding(5) var<storage,read_write> spec: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let idx = g.x; if (idx >= u.W*u.S) { return; }
  let c = idx / u.S; let p = idx % u.S; let i = p / u.ntp; let j = p % u.ntp;
  let gb = (c*u.nx+i)*u.mt; let ab = j*u.mt;
  var s = 0.0;
  for (var tm=0u; tm<u.mt; tm++) { s += At[ab+tm]*Gr[gb+tm] + Bt2[ab+tm]*Gi[gb+tm]; }
  spec[idx] = s;
}`,Tr=nt+`
@group(0) @binding(1) var<storage,read> v: array<f32>;
@group(0) @binding(2) var<storage,read> spec: array<f32>;
@group(0) @binding(3) var<storage,read> Ww: array<f32>;
@group(0) @binding(4) var<storage,read> Wb: array<f32>;
@group(0) @binding(5) var<storage,read_write> nv: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let idx = g.x; if (idx >= u.W*u.S) { return; }
  let o = idx / u.S; let p = idx % u.S;
  var acc = Wb[o]; let wb = o*u.W;
  for (var ic=0u; ic<u.W; ic++) { acc += Ww[wb+ic]*v[ic*u.S+p]; }
  nv[idx] = gelu(spec[idx] + acc);
}`,Wr=nt+`
@group(0) @binding(1) var<storage,read> v: array<f32>;
@group(0) @binding(2) var<storage,read> P1w: array<f32>;
@group(0) @binding(3) var<storage,read> P1b: array<f32>;
@group(0) @binding(4) var<storage,read> P2w: array<f32>;
@group(0) @binding(5) var<storage,read> P2b: array<f32>;
@group(0) @binding(6) var<storage,read_write> field: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let idx = g.x; if (idx >= u.nx*u.nt) { return; }
  let i = idx / u.nt; let j = idx % u.nt;
  let p = i*u.ntp + j;
  var outv = P2b[0];
  for (var o=0u; o<128u; o++) {
    var s = P1b[o]; let r = o*u.W;
    for (var c=0u; c<u.W; c++) { s += P1w[r+c]*v[c*u.S+p]; }
    outv += P2w[o]*gelu(s);
  }
  field[j*u.nx+i] = outv;
}`;function Sr(t,r,e){return t.createBuffer({size:Math.max(16,r),usage:e})}function et(t,r){const e=t.createBuffer({size:Math.max(16,r.byteLength),usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});return t.queue.writeBuffer(e,0,r),e}async function Gr(t,r,e,a,s,c,o){var Y,ot;const l=(Y=globalThis.navigator)==null?void 0:Y.gpu;if(!l)return null;let i;try{const S=await l.requestAdapter();if(!S)return null;i=await S.requestDevice()}catch{return null}(ot=i.addEventListener)==null||ot.call(i,"uncapturederror",S=>{var E;return console.warn("WebGPU error:",(E=S.error)==null?void 0:E.message)});const u=Math.max(1,Math.round(o*r)),f=r+u,n=t*f,d=s,m=c,w=e,h=a,p=_r(t,f,w,h),{mx:b,mt:A,KX:M}=p,v=GPUBufferUsage.STORAGE,k=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC,P=(S,E=v)=>Sr(i,S*4,E),y={u0:P(t,v|GPUBufferUsage.COPY_DST),v:P(d*n,v|GPUBufferUsage.COPY_DST),nv:P(d*n,k),spec:P(d*n),Mr:P(d*t*A),Mi:P(d*t*A),Xr:P(d*M*A),Xi:P(d*M*A),Or:P(d*M*A),Oi:P(d*M*A),Gr:P(d*t*A),Gi:P(d*t*A),field:P(r*t,k),BtR:et(i,p.BtR),BtI:et(i,p.BtI),BxR:et(i,p.BxR),BxI:et(i,p.BxI),IBxR:et(i,p.IBxR),IBxI:et(i,p.IBxI),At:et(i,p.At),Bt2:et(i,p.Bt2)},U=i.createBuffer({size:48,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});i.queue.writeBuffer(U,0,new Uint32Array([t,f,r,d,b,A,M,w,h,n]));const j=i.createBuffer({size:Math.max(16,r*t*4),usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ}),F=S=>i.createComputePipeline({layout:"auto",compute:{module:i.createShaderModule({code:S}),entryPoint:"main"}}),R={lift:F(Pr),fwdT:F(xr),fwdX:F(jr),modemix:F(Rr),invX:F(Xr),invT:F(kr),wconv:F(Tr),proj:F(Wr)},$=(S,E)=>i.createBindGroup({layout:S.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:U}},...E.map((g,J)=>({binding:J+1,resource:{buffer:g}}))]}),C={fwdT:$(R.fwdT,[y.v,y.BtR,y.BtI,y.Mr,y.Mi]),fwdX:$(R.fwdX,[y.Mr,y.Mi,y.BxR,y.BxI,y.Xr,y.Xi]),invX:$(R.invX,[y.Or,y.Oi,y.IBxR,y.IBxI,y.Gr,y.Gi]),invT:$(R.invT,[y.Gr,y.Gi,y.At,y.Bt2,y.spec])},Q=new Map;return{uploadModel(S,E){const g=W=>et(i,E.tensors.get(W)),J=g("lift.weight"),it=g("lift.bias"),z=g("proj1.weight"),yt=g("proj1.bias"),Z=g("proj2.weight"),wt=g("proj2.bias"),dt=[],x=[];for(let W=0;W<m;W++)dt.push($(R.modemix,[y.Xr,y.Xi,g(`spectral.${W}.weights1:real`),g(`spectral.${W}.weights1:imag`),g(`spectral.${W}.weights2:real`),g(`spectral.${W}.weights2:imag`),y.Or,y.Oi])),x.push($(R.wconv,[y.v,y.spec,g(`w.${W}.weight`),g(`w.${W}.bias`),y.nv]));Q.set(S,{lift:$(R.lift,[y.u0,J,it,y.v]),modemix:dt,wconv:x,proj:$(R.proj,[y.v,z,yt,Z,wt,y.field])})},async forward(S,E,g){const J=Q.get(S);i.queue.writeBuffer(y.u0,0,new Float32Array(E));const it=i.createCommandEncoder(),z=(Z,wt,dt)=>{const x=it.beginComputePass();x.setPipeline(Z),x.setBindGroup(0,wt),x.dispatchWorkgroups(Math.ceil(dt/64)),x.end()};z(R.lift,J.lift,d*n);for(let Z=0;Z<m;Z++)z(R.fwdT,C.fwdT,d*t*A),z(R.fwdX,C.fwdX,d*M*A),z(R.modemix,J.modemix[Z],d*M*A),z(R.invX,C.invX,d*t*A),z(R.invT,C.invT,d*n),z(R.wconv,J.wconv[Z],d*n),it.copyBufferToBuffer(y.nv,0,y.v,0,d*n*4);z(R.proj,J.proj,t*r),it.copyBufferToBuffer(y.field,0,j,0,r*t*4),i.queue.submit([it.finish()]),await j.mapAsync(GPUMapMode.READ);const yt=new Float64Array(new Float32Array(j.getMappedRange().slice(0)));return j.unmap(),yt}}}let st=null,It=null,vt=null,_t=null,ht=null,Kt=!1,zt=0,Yt=0,At=!1;async function Or(t,r){if(!Kt){Kt=!0;try{const e=await Gr(t,r,st.modesX,st.modesT,st.width,st.nLayers,st.tPadFrac);if(!e)return;e.uploadModel("fno",st),e.uploadModel("pino",It),ht=e,zt=t,Yt=r}catch{ht=null}}}function $r(t){let r=0;for(let e=0;e<t.length;e++){const a=Math.abs(t[e]);if(!Number.isFinite(a))return!1;a>r&&(r=a)}return r<100}async function qt(t,r,e,a,s){if(ht&&a===zt&&s===Yt){try{const c=await ht.forward(t,e,s);if($r(c))return At=!0,c}catch{}ht=null}return At=!1,rr(r,e,s)}const V=self;function Ft(t,r,e){return{b64:Jt(Float32Array.from(t)),nx:r,nt:e}}function Pt(t){return Float64Array.from(Qt(t.b64))}V.onmessage=async t=>{var e;const r=t.data;if(r.type==="init"){const a=r.base||"/",[s,c,o,l]=await Promise.all([jt(`${a}weights/fno.bin`,`${a}weights/fno.json`),jt(`${a}weights/pino.bin`,`${a}weights/pino.json`),fetch(`${a}data/classic.json`).then(i=>i.json()),fetch(`${a}data/heldout.json`).then(i=>i.json())]);st=s,It=c,vt={classic:Pt(o.truth.field),heldout:Pt(l.truth.field)},_t=(e=o.predictions)!=null&&e.pinn?Pt(o.predictions.pinn.field):null,V.postMessage({type:"ready"});return}if(r.type==="simulate"){const{id:a,nu:s,nx:c,nt:o,preset:l,params:i}=r;let u=Float64Array.from(r.u0);l==="heldout"&&vt&&(u=Float64Array.from(vt.heldout.subarray(0,c))),V.postMessage({type:"ood",id:a,...gr(u)});const f=new Float64Array(o);for(let b=0;b<o;b++)f[b]=b/(o-1);await Or(c,o);let n=performance.now();const d=await qt("fno",st,u,c,o);V.postMessage({type:"prediction",id:a,model:"fno",field:Ft(d,c,o),ms:performance.now()-n,accel:At}),n=performance.now();const m=await qt("pino",It,u,c,o);V.postMessage({type:"prediction",id:a,model:"pino",field:Ft(m,c,o),ms:performance.now()-n,accel:At});let w=null;l==="classic"&&_t?(w=_t,V.postMessage({type:"prediction",id:a,model:"pinn",field:Ft(w,c,o),ms:0}),V.postMessage({type:"pinn_status",id:a,status:null})):V.postMessage({type:"pinn_status",id:a,status:"RETRAIN_REQUIRED"}),n=performance.now();const h=Ir(l,i||{},u,s,c,o,vt);V.postMessage({type:"truth",id:a,source:h.source,field:Ft(h.field,c,o),ms:performance.now()-n});const p={fno:Bt(d,h.field,o,c,f,s),pino:Bt(m,h.field,o,c,f,s)};w&&(p.pinn=Bt(w,h.field,o,c,f,s)),V.postMessage({type:"metrics",id:a,per_model:p})}}})();
